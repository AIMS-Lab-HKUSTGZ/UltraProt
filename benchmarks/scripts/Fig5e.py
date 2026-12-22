import csv
import gzip
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / Path(__file__).stem


def write(name, fields, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def main():
    methods = [
        "UltraProt+",
        "UltraProt",
        "MSFragger",
        "Sage",
        "MaxQuant",
        "Traditional union",
    ]
    totals = defaultdict(lambda: np.zeros((20, 7), dtype=np.int64))
    seen = set()
    rows = []
    with gzip.open(DATA / "signal.csv.gz", "rt") as f:
        for raw, records in groupby(csv.DictReader(f), lambda r: r["raw"]):
            if raw in seen:
                raise ValueError(raw)
            seen.add(raw)
            group = list(records)
            (region,) = {r["region"] for r in group}
            if len({r["peptide_key"] for r in group}) != len(group):
                raise ValueError(raw)
            area = np.array([float(r["reference_area"]) for r in group])
            flags = np.array([[int(r[m]) for m in methods[:-1]] for r in group])
            if not (
                np.isfinite(area).all()
                and (area > 0).all()
                and np.isin(flags, [0, 1]).all()
                and flags.any(axis=1).all()
            ):
                raise ValueError(raw)
            _, idx, n = np.unique(area, return_inverse=True, return_counts=True)
            pct = ((n.cumsum() - n / 2) / len(area))[idx.ravel()]
            bins = np.searchsorted(np.linspace(0, 1, 21)[1:], pct, side="left")
            counts = np.zeros((20, 7), dtype=np.int64)
            np.add.at(
                counts,
                bins,
                np.column_stack(
                    [np.ones(len(area), dtype=int), flags, flags[:, 2:].any(axis=1)]
                ),
            )
            for name in [region, "All"]:
                totals[name] += counts
            rows.extend(
                (raw, region, k, m, int(row[0]), int(row[j]))
                for k, row in enumerate(counts, 1)
                for j, m in enumerate(methods, 1)
            )
    write("5e_per_raw", "raw region bin method reference quantified", rows)
    for name, step in [("5e", 1), ("5e_quartiles", 5)]:
        curves = []
        for region, counts in sorted(totals.items()):
            for k, row in enumerate(counts.reshape(-1, step, 7).sum(axis=1), 1):
                for j, m in enumerate(methods, 1):
                    curves.append((region, k, m, row[0], row[j], row[j] / row[0]))
        write(name, "region bin method reference quantified coverage", curves)


if __name__ == "__main__":
    main()
