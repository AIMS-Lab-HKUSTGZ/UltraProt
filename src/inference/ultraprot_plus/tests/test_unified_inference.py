from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch import nn

from src.inference.ultraprot_plus.adapters import adapt_tables, write_bundle
from src.inference.ultraprot_plus.pipeline import teacher_forcing_bundle
from src.inference.ultraprot_plus.schema import COMMON_FEATURES, load_adaptation_features, load_bundle, model_matrix, validate_frames
from src.inference.ultraprot_plus.teacher_forcing import TeacherForcingScorer, reduce_token_logps, tokenize_candidate

VOCAB = {name: i for i, name in enumerate(["[PAD]", "[DEC]", "[EOS]", "A", "L", "I", "C(carbamidomethyl)", "M(ox)", "(acetyl)"])}


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, spectrum, mask, precursor):
        self.calls += 1
        memory = precursor[:, :1, None] / 1000.
        return memory, torch.ones(memory.shape[:2], dtype=torch.bool), precursor


class FakeDecoder(nn.Module):
    def __init__(self, uniform=False):
        super().__init__()
        self.config = SimpleNamespace(max_position_embeddings=100)
        self.uniform = uniform

    def forward(self, input_ids, attention_mask, encoder_hidden_states, encoder_attention_mask,
                use_cache=False, return_dict=True, is_decoder=True):
        assert use_cache is False and is_decoder is True
        n, width = input_ids.shape
        if self.uniform:
            logits = torch.zeros(n, width, len(VOCAB))
        else:
            # Explicitly causal logits; no future token can affect a prefix score.
            target = (input_ids.cumsum(-1).float() + encoder_hidden_states[:, 0, 0, None]) % len(VOCAB)
            logits = -(torch.arange(len(VOCAB))[None, None, :] - target[..., None]).square() / 5.
        return SimpleNamespace(logits=logits)


class FakeModel(nn.Module):
    def __init__(self, uniform=False):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.spectrum_encoder = FakeEncoder()
        self.pep_decoder = FakeDecoder(uniform)


class FakeProcessor:
    def _process_peaks(self, mz, intensity, precursor_mz, charge):
        return torch.tensor(np.array([mz, intensity]).T, dtype=torch.float32), np.arange(len(mz))


def example_frames():
    spectra = pl.DataFrame({"spectrum_id": ["s1", "s2"], "mz_array": [[100., 200.], [300., 400.]],
        "intensity_array": [[1., .5], [.2, 1.]], "precursor_mz": [500., 700.],
        "precursor_charge": [2, 3], "cysteine_mode": ["free", "carbamidomethyl"]})
    candidates = pl.DataFrame({"candidate_id": ["c1", "c2", "c3", "c4"],
        "spectrum_id": ["s1", "s1", "s2", "s2"], "peptide": ["ALA", "AC", "AC", "ALA"],
        "native_score": [.5, .4, .7, .6]})
    return spectra, candidates


class TokenTests(unittest.TestCase):
    def test_free_c_is_not_silently_alkylated(self):
        self.assertEqual(tokenize_candidate("AC", VOCAB, "free").status, "unsupported_free_cysteine")
        self.assertEqual(tokenize_candidate("AC", VOCAB, "carbamidomethyl").status, "ok")
        self.assertEqual(tokenize_candidate("AC(carbamidomethyl)", VOCAB, "free").status, "ok")

    def test_modifications_and_il(self):
        a = tokenize_candidate("(acetyl)AI", VOCAB, "free")
        b = tokenize_candidate("(acetyl)AL", VOCAB, "free")
        self.assertEqual(a.token_ids, b.token_ids)
        self.assertEqual(a.status, "ok")
        self.assertEqual(tokenize_candidate("AC[+57.021464]", VOCAB, "free").status, "ok")

    def test_unknown_and_lengths_fail_without_pad_or_truncation(self):
        self.assertNotEqual(tokenize_candidate("AZ", VOCAB, "free").status, "ok")
        self.assertNotEqual(tokenize_candidate("A[PAD]L", VOCAB, "free").status, "ok")
        self.assertEqual(tokenize_candidate("AAAA", VOCAB, "free", 4).status, "sequence_too_long_not_truncated")


class ScoreTests(unittest.TestCase):
    def inputs(self):
        return torch.ones(2, 3, 2), torch.zeros(2, 3, dtype=torch.bool), torch.tensor([[500., 2.], [700., 3.]])

    def test_raw_log_likelihood_eos_pad_and_length_normalization(self):
        model = FakeModel(uniform=True)
        scorer = TeacherForcingScorer(model, VOCAB)
        rows = scorer.score(*self.inputs(), ["A", "ALA"], [0, 1], ["free", "free"])
        for row, count in zip(rows, [2, 4]):
            self.assertEqual(row["tf_token_count"], count)
            self.assertAlmostEqual(row["tf_mean_logp"], -math.log(len(VOCAB)), places=6)
            self.assertAlmostEqual(row["tf_sum_logp"], -count * math.log(len(VOCAB)), places=6)
            self.assertAlmostEqual(row["tf_eos_logp"], -math.log(len(VOCAB)), places=6)
        self.assertEqual(model.spectrum_encoder.calls, 1)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_batched_teacher_forcing_matches_autoregressive_prefix_scoring(self):
        model = FakeModel()
        scorer = TeacherForcingScorer(model, VOCAB)
        inputs = self.inputs()
        result = scorer.score(*inputs, ["ALA"], [0], ["free"])[0]
        memory, mask, _ = model.spectrum_encoder(*inputs)
        sequence = [VOCAB["[DEC]"], *tokenize_candidate("ALA", VOCAB, "free").token_ids]
        total = 0.
        for step in range(1, len(sequence)):
            ids = torch.tensor([sequence[:step]])
            out = model.pep_decoder(ids, torch.ones_like(ids, dtype=torch.bool), memory[:1], mask[:1])
            total += float(out.logits[0, -1].log_softmax(-1)[sequence[step]])
        self.assertAlmostEqual(result["tf_sum_logp"], total, places=5)

    def test_order_batch_size_and_duplicates(self):
        args = self.inputs()
        p, indices, chemistry = ["ALA", "AC", "ALA"], [0, 1, 0], ["free", "carbamidomethyl", "free"]
        a = TeacherForcingScorer(FakeModel(), VOCAB, candidate_batch_size=1).score(*args, p, indices, chemistry)
        order = [2, 0, 1]
        b = TeacherForcingScorer(FakeModel(), VOCAB, candidate_batch_size=3).score(*args,
            [p[i] for i in order], [indices[i] for i in order], [chemistry[i] for i in order])
        for j, i in enumerate(order):
            self.assertAlmostEqual(a[i]["tf_mean_logp"], b[j]["tf_mean_logp"], places=6)
        self.assertEqual(a[0], a[2])

    def test_unsupported_candidate_retained(self):
        rows = TeacherForcingScorer(FakeModel(), VOCAB).score(*self.inputs(), ["AC", "ALA"], [0, 0], ["free", "free"])
        self.assertIsNone(rows[0]["tf_mean_logp"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["tf_status"], "ok")


class ContractTests(unittest.TestCase):
    def test_labels_and_unknown_columns_rejected(self):
        s, c = example_frames()
        validate_frames(s, c)
        for name in ["is_decoy", "q_value", "catboost_score_fitall", "affinity_percentile_rank"]:
            with self.assertRaises(ValueError):
                validate_frames(s, c.with_columns(pl.lit(0).alias(name)))

    def test_adapters_do_not_use_source_labels(self):
        s, c = example_frames()
        s = s.rename({"spectrum_id": "scan"}).drop("cysteine_mode")
        c = c.rename({"spectrum_id": "scan"}).drop("candidate_id").with_columns(pl.Series("is_decoy", [True, False, True, False]))
        maps = {name: name for name in s.columns if name != "scan"}
        s1, c1 = adapt_tables(s, c, ["scan"], maps, {"peptide": "peptide", "native_score": "native_score"}, "carbamidomethyl")
        s2, c2 = adapt_tables(s, c.with_columns(~pl.col("is_decoy")), ["scan"], maps,
                               {"peptide": "peptide", "native_score": "native_score"}, "carbamidomethyl")
        self.assertTrue(s1.equals(s2))
        self.assertTrue(c1.equals(c2))
        self.assertEqual(c1.height, c.height)

    def test_feature_matrix_has_fixed_nine_tf_values_and_masks(self):
        frame = pl.DataFrame({name: [None, 1.] for name in COMMON_FEATURES}, schema={n: pl.Float64 for n in COMMON_FEATURES})
        x = model_matrix(frame)
        self.assertEqual(x.shape, (2, 18))
        self.assertTrue((x[0, :9] == 0).all() and (x[0, 9:] == 1).all())
        self.assertIn("tf_mean_logp", COMMON_FEATURES)
        self.assertNotIn("denovo_support", COMMON_FEATURES)
        with self.assertRaises(ValueError):
            model_matrix(frame.with_columns(pl.lit(False).alias("is_decoy")))
        with self.assertRaises(ValueError):
            model_matrix(frame.with_columns(pl.lit(1.).alias("denovo_support")))

    def test_bundle_hash_and_pipeline_partial_status(self):
        s, c = example_frames()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = write_bundle(root / "input", s, c)
            _, ss, cc = load_bundle(manifest)
            self.assertEqual(ss.height, 2)
            self.assertEqual(cc.height, 4)
            receipt = teacher_forcing_bundle(manifest, root / "out", FakeModel(), VOCAB, FakeProcessor())
            self.assertFalse(receipt["production_ready"])
            evidence = pl.read_parquet(root / "out/candidate_evidence.parquet")
            self.assertEqual(evidence.height, c.height)
            self.assertEqual(evidence.filter(pl.col("tf_status") == "unsupported_free_cysteine").height, 1)
            self.assertTrue(all(name not in evidence.columns for name in ["is_decoy", "q_value"]))
            matrix = pl.read_parquet(root / "out/features_only.parquet")
            self.assertEqual(model_matrix(matrix).shape, (4, 18))
            self.assertFalse(receipt["agreement_provider_enabled"])
            self.assertNotIn("de_novo_support", receipt["pending_providers"])
            with self.assertRaises(ValueError):
                load_adaptation_features(root / "out")
            with self.assertRaises(FileExistsError):
                write_bundle(root / "input", s, c)
            with (root / "input/candidates.parquet").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaises(ValueError):
                load_bundle(manifest)


if __name__ == "__main__":
    unittest.main()
