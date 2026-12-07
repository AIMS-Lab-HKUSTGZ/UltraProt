#!/usr/bin/env python3
"""Export float32 inference-only ``ultraprot-weights-v1`` .pt weights from Lightning .ckpt files."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_unused_crossattn(key: str) -> bool:
    return key.startswith(("pep_encoder.", "base_encoder.")) and ".crossattention." in key


def _dedup_pretrain_tied_storages(clean: dict[str, torch.Tensor]) -> int:
    """Share underlying storages for encoder-decoder tied weights so torch.save writes them once."""
    tied_pairs = [
        (
            "pep_decoder.bert.embeddings.word_embeddings.weight",
            "pep_encoder.embeddings.word_embeddings.weight",
        ),
        (
            "pep_decoder.cls.predictions.decoder.bias",
            "pep_decoder.cls.predictions.bias",
        ),
    ]
    for layer_idx in range(12):
        for proj in ("query", "key", "value"):
            for suffix in ("weight", "bias"):
                tied_pairs.append((
                    f"pep_decoder.bert.encoder.layer.{layer_idx}.attention.self.{proj}.{suffix}",
                    f"pep_encoder.encoder.layer.{layer_idx}.attention.self.{proj}.{suffix}",
                ))
    n_shared = 0
    for dst_k, src_k in tied_pairs:
        if dst_k in clean and src_k in clean and torch.equal(clean[dst_k], clean[src_k]):
            clean[dst_k] = clean[src_k]
            n_shared += 1
    return n_shared


def export_checkpoint(
    task: str,
    input_ckpt: Path,
    output_pt: Path,
    model_config_path: Path,
    verify: bool = True,
) -> dict:
    ckpt = torch.load(input_ckpt, map_location="cpu", weights_only=False, mmap=True)
    sd = ckpt["state_dict"]

    clean: dict[str, torch.Tensor] = {}
    aux_heads: dict[str, torch.Tensor] = {}
    dropped_keys = 0
    dropped_elems = 0

    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        if k.startswith("model."):
            nk = k[len("model."):]
            if _is_unused_crossattn(nk):
                dropped_keys += 1
                dropped_elems += v.numel()
                continue
            clean[nk] = v.detach().cpu().contiguous()
        elif task == "pretrain":
            aux_heads[k] = v.detach().cpu().contiguous()

    n_tied = _dedup_pretrain_tied_storages(clean) if task == "pretrain" else 0

    payload: dict = {
        "model_state_dict": clean,
        "ultraprot_format": "ultraprot-weights-v1",
        "epoch": int(ckpt.get("epoch", 0)),
        "global_step": int(ckpt.get("global_step", 0)),
        "source_checkpoint_sha256": sha256_file(input_ckpt),
    }

    if task == "pretrain":
        payload["aux_heads_state_dict"] = aux_heads
        payload["config_name"] = "configuration_i_pretrain"
        payload["architecture"] = {
            "embed_dim": 512,
            "max_charge": 10,
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
            "vocab_size_encoder": 33,
            "vocab_size_decoder": 32,
            "encoder_add_cross_attention": False,
            "decoder_add_cross_attention": True,
        }
    elif task == "intensity":
        payload["config_name"] = "configuration_ii_fragment_intensity"
        payload["architecture"] = {
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 3072,
            "vocab_size": 33,
            "max_by_charge": 3,
            "output_dim": 882,
            "output_order": "charge(3) x neutral_loss(3) x ion_series(2: b,y) x position(49)",
            "add_cross_attention": False,
            "unknown_nce_default": 0.25,
            "nce_scale": "normalized_fraction_0_to_1",
        }
    elif task == "rt":
        payload["config_name"] = "configuration_iii_rt_regression"
        payload["task"] = "rt"
        payload["standardization"] = {"mean": 55.939142, "std": 43.670212, "unit": "iRT"}
    elif task == "ccs":
        payload["config_name"] = "configuration_iv_ccs_regression"
        payload["task"] = "ccs"
        payload["standardization"] = {"mean": 475.545205, "std": 109.083740, "unit": "angstrom^2"}

    output_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_pt)

    reloaded = torch.load(output_pt, map_location="cpu", weights_only=True)
    receipt = {
        "file": output_pt.name,
        "bytes": output_pt.stat().st_size,
        "sha256": sha256_file(output_pt),
        "source_bytes": input_ckpt.stat().st_size,
        "source_sha256": payload["source_checkpoint_sha256"],
        "epoch": payload["epoch"],
        "global_step": payload["global_step"],
        "tied_tensor_pairs_shared": n_tied,
        "dropped_unused_crossattention_keys": dropped_keys,
        "dropped_unused_crossattention_elements": dropped_elems,
        "weights_only_load": True,
    }

    if verify:
        cfg = yaml.safe_load(model_config_path.read_text())
        med = copy.deepcopy(cfg["med_config"])
        med["layer_norm_eps"] = float(med["layer_norm_eps"])
        med["add_cross_attention"] = False
        if task == "pretrain":
            from src.models.ultraprot import UltraProt
            m = UltraProt(med_config=med, embed_dim=512, max_charge=10)
            m.load_state_dict(reloaded["model_state_dict"], strict=True)
            m._tie_weights()
            receipt["core_unique_parameters"] = sum(p.numel() for p in set(m.parameters()))
            receipt["aux_head_parameters"] = sum(v.numel() for v in reloaded["aux_heads_state_dict"].values())
        elif task == "intensity":
            from src.models.ultraprot_simu import UltraProtSimu
            m = UltraProtSimu(med_config=med, max_by_charge=3)
            m.load_state_dict(reloaded["model_state_dict"], strict=True)
            receipt["active_unique_parameters"] = sum(p.numel() for p in set(m.parameters()))
        else:
            from src.models.ultraprot_property import UltraProtProperty
            m = UltraProtProperty(med_config=med)
            m.load_state_dict(reloaded["model_state_dict"], strict=True)
            receipt["active_unique_parameters"] = sum(p.numel() for p in set(m.parameters()))

    receipt_path = output_pt.with_suffix(".json")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["pretrain", "intensity", "rt", "ccs"])
    parser.add_argument("--input", type=Path, required=True, help="Raw PyTorch Lightning .ckpt path")
    parser.add_argument("--output", type=Path, required=True, help="Output slim .pt path")
    parser.add_argument(
        "--model-config",
        type=Path,
        default=REPO_ROOT / "src/configs/model/model_default.yaml",
    )
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    receipt = export_checkpoint(
        task=args.task,
        input_ckpt=args.input,
        output_pt=args.output,
        model_config_path=args.model_config,
        verify=not args.no_verify,
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
