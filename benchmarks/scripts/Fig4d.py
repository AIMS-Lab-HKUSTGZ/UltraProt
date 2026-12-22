import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / Path(__file__).stem


def write(name, fields, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def main():
    groups = defaultdict(list)
    with gzip.open(DATA / "hla_predictions.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            for metric in ["affinity_percentile", "presentation_percentile"]:
                groups[r["method"], metric].append(float(r[metric]))
    bound = np.arcsinh(100 / 0.02)
    grid = np.linspace(0, bound, 450)
    stats = []
    curves = []
    for (m, k), x in sorted(groups.items()):
        stats.append(
            [m, k, len(x), np.mean(x), *np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])]
        )
        sample = np.arcsinh(np.array(x) / 0.02)
        bandwidth = 0.18 * sample.std(ddof=1)

        # Constant Gaussian normalization cancels when scaling to the peak height.
        def kde(points, sample=sample, bandwidth=bandwidth):
            return np.concatenate(
                [
                    np.exp(-0.5 * ((chunk[:, None] - sample) / bandwidth) ** 2).sum(
                        axis=1
                    )
                    for chunk in np.array_split(points, 15)
                ]
            )

        y = kde(grid) + kde(-grid) + kde(2 * bound - grid)
        curves.extend((m, k, t, v) for t, v in zip(grid, 0.76 * y / y.max()))
    write("4d_distribution", "method metric n mean q05 q25 median q75 q95", stats)
    write("4d_density", "method metric asinh_percentile normalized_density", curves)
    evidence = defaultdict(Counter)
    with gzip.open(DATA / "evidence.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            bits = "".join(
                r[k] for k in ["atlas_ms", "repeat_support", "joint_prediction"]
            )
            if len(bits) != 3 or set(bits) - set("01"):
                raise ValueError(bits)
            evidence[r["group"]][bits] += 1
    write(
        "4d_patterns",
        "group pattern count",
        [
            (g, k, c[k])
            for g, c in evidence.items()
            for k in (format(i, "03b") for i in range(8))
        ],
    )
    rows = []
    for g, c in evidence.items():
        for threshold in [1, 2, 3]:
            hit = sum(v for k, v in c.items() if k.count("1") >= threshold)
            rows.append((g, threshold, sum(c.values()), hit, hit / sum(c.values())))
    write("4d_support", "group minimum n hits fraction", rows)


if __name__ == "__main__":
    main()
