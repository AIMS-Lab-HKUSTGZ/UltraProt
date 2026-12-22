#!/usr/bin/env python3
"""Compare the 45-spectrum demo with the bundled A800 reference (standard library)."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys

REFERENCE = Path(__file__).resolve().parents[1] / "examples/expected_output"
TABLES = (
    "database_search_top1", "denovo_predictions", "clustering_assignments",
    "property_predictions", "ultraprot_plus_identities", "ultraprot_plus_evidence",
    "ultraprot_plus_rescored",
)
# Absolute tolerances for floating-point and CatBoost differences across devices.
# Labels, counts, peptide calls, missing-value locations and winners must agree.
LIMITS = {
    "native_score": 0.002, "confidence": 0.002, "tf_mean_logp": 0.01,
    "predicted_irt": 0.05, "predicted_ccs_angstrom2": 0.05, "rt_error": 0.05,
    "fragment_cosine": 0.001, "spectral_cosine": 0.001,
    "fragment_coverage": 1e-7, "matched_intensity": 1e-7,
    "precursor_error": 1e-7, "fragment_error": 1e-7,
    "ultraprot_plus_margin": 0.1, "ultraprot_plus_score": 0.1,
}


def check_summary(actual, expected, path=""):
    """Compare all reported task metrics except annotations unique to the reference."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f"Invalid object at {path or 'summary.json'}")
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"Missing metric {path}{key}")
            check_summary(actual[key], value, path + key + ".")
    elif isinstance(expected, float):
        # Summary correlations and recalls are rounded to four decimal places.
        bound = 0.1 if "angstrom2" in path or "_sec." in path else 0.001
        if type(actual) not in (int, float) or not math.isclose(actual, expected, abs_tol=bound, rel_tol=0):
            raise ValueError(f"{path[:-1]} expected {expected} ± {bound}, got {actual}")
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{path[:-1]} expected {expected}, got {actual}")


def table(folder, name):
    """Candidate order can vary with native scores, so match by spectrum and peptide."""
    path = folder / (name + ".tsv")
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source, delimiter="\t", strict=True)
        fields = rows.fieldnames
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(f"Missing or duplicate headers in {path.name}")
        result = {}
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row in {path.name} at line {rows.line_num}")
            key = row["spectrum_id"], row["peptide"] if "candidate_id" in row else ""
            if key in result:
                raise ValueError(f"Duplicate entry in {path.name} at line {rows.line_num}")
            result[key] = row
        return set(fields), result


def winners(scores, identities):
    best = {}
    for key, row in scores.items():
        spectrum, peptide = key
        # Mirror the demo's decoy-first tie break.
        rank = float(row["ultraprot_plus_score"]), identities[key]["is_decoy"] == "True"
        if spectrum not in best or rank > best[spectrum][0]:
            best[spectrum] = rank, peptide
    return {s: p for s, (_, p) in best.items()}


def verify(output):
    expected = json.loads((REFERENCE / "summary.json").read_text(encoding="utf-8"))
    observed = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    # The reference includes extra information from the release-time validation.
    for key in ("catboost_version_verified", "in_memory_determinism_max_diff", "native_top1_exact_il_hits"):
        expected["task7_ultraprot_plus"].pop(key, None)
    for key in ("device", "gpu_name", "timings_sec"):
        del expected[key]
    check_summary(observed, expected)
    duration = observed["timings_sec"]["total_wall_sec"]
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid total_wall_sec")
    if not isinstance(observed["device"], str) or not observed["device"].strip():
        raise ValueError("Missing inference device")

    row_counts, differences = {}, {}
    for name in TABLES:
        columns, ref = table(REFERENCE, name)
        actual_columns, rows = table(output, name)
        if actual_columns != columns or rows.keys() != ref.keys():
            raise ValueError(f"{name}.tsv columns or row identifiers differ from the reference")
        row_counts[name] = len(rows)
        if name == "ultraprot_plus_identities":
            ids, ref_ids = rows, ref
            if {v["candidate_id"] for v in rows.values()} != {v["candidate_id"] for v in ref.values()}:
                raise ValueError("Missing or duplicate candidate IDs")
        if name == "clustering_assignments":
            # Cluster IDs can be permuted without changing the partition.
            pairs = {(ref[k]["cluster_id"], rows[k]["cluster_id"]) for k in rows}
            if len(pairs) != observed["task3_spectral_clustering"]["n_clusters"] or \
                    {x for _, x in pairs} != {r["cluster_id"] for r in ref.values()}:
                raise ValueError("Spectral clustering assignments differ")
        for key, row in rows.items():
            for column, target in ref[key].items():
                value = row[column]
                if column == "candidate_id":
                    target = ids[key]["candidate_id"]
                if column == "cluster_id" or value == target:
                    continue
                if column in LIMITS and target and value:
                    error = abs(float(value) - float(target))
                    if error <= LIMITS[column]:
                        differences[column] = max(differences.get(column, 0), error)
                        continue
                raise ValueError(f"{name}.tsv {key} {column} expected {target!r}, got {value!r}")
        if name == "ultraprot_plus_rescored" and winners(rows, ids) != winners(ref, ref_ids):
            raise ValueError("Top-ranked peptides after rescoring differ from the reference")

    n = observed["n_spectra"]
    ccs = observed["task6_ccs_prediction"]
    tasks = {
        "Database search": f"{observed['task1_database_search']['mass_window_top1_hits']}/{n}",
        "De novo sequencing": f"{observed['task2_denovo_sequencing']['exact_il_hits']}/{n}",
        "Spectral clustering": f"purity {observed['task3_spectral_clustering']['purity']:.4f}",
        "Fragment intensity": f"median cosine {observed['task4_fragment_intensity']['median_cosine']:.4f}",
        "Retention time": f"Pearson r {observed['task5_rt_prediction']['pearson_r']:.4f}",
        "Collision cross-section": f"{ccs['min_angstrom2']:.2f}–{ccs['max_angstrom2']:.2f} Å²",
        "UltraProt+ rescoring": f"{observed['task7_ultraprot_plus']['ultraprot_plus_top1_exact_il_hits']}/{n}",
    }
    return {"passed": True, "device": observed["device"], "demo_seconds": duration, "tasks": tasks,
            "rows": row_counts, "max_absolute_differences": differences, "column_tolerances": LIMITS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    output = parser.parse_args().output_dir
    try:
        report = verify(output)
    except (OSError, csv.Error, ValueError, KeyError, TypeError, OverflowError) as exc:
        report = {"passed": False, "error": str(exc)}
    if report["passed"]:
        print(f"\nπ-UltraProt  ·  {report['device']}  ·  {report['demo_seconds']:.2f} s after imports")
        for task, value in report["tasks"].items():
            print(f"  PASS  {task:<26} {value}")
        print("All 7 tasks passed the reference checks.")
    else:
        print(f"Demo verification failed: {report['error']}", file=sys.stderr)
    if output.is_dir():
        (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
