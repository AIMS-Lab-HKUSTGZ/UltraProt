import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "data" / Path(__file__).stem


def write(name, fields, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def main():
    methods = ["UltraProt+", "UltraProt", "MSFragger", "Sage", "MaxQuant"]
    with gzip.open(DATA / "abundance.csv.gz", "rt") as f:
        genes = sorted(
            csv.DictReader(f), key=lambda r: (float(r["median_iFOT"]), r["gene"])
        )
    if len({r["gene"] for r in genes}) != len(genes):
        raise ValueError("Duplicate gene")
    rows = []
    start = 0
    for d in range(1, 11):
        stop = 1 + (len(genes) - 1) * d // 10
        group = genes[start:stop]
        for m in methods:
            n = sum(int(r[m]) for r in group)
            rows.append(
                (
                    d,
                    m,
                    len(group),
                    n,
                    n / len(group),
                    group[0]["median_iFOT"],
                    group[-1]["median_iFOT"],
                )
            )
        start = stop
    write(
        "5f_deciles",
        "decile method reference_genes quantified_genes detected_fraction min_iFOT max_iFOT",
        rows,
    )
    layers = defaultdict(dict)
    with gzip.open(DATA / "sequence_coverage.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            for layer in ["identified", "quantified"]:
                g = layers[layer, r["method"]]
                if r["protein_group"] in g:
                    raise ValueError("Duplicate protein")
                g[r["protein_group"]] = 100 * int(r[layer]) / int(r["length"])
    if len(layers) != 10 or any(
        g.keys() != next(iter(layers.values())).keys() for g in layers.values()
    ):
        raise ValueError("Protein sets differ")
    write(
        "5f_coverage",
        "layer method n mean_coverage_percent",
        [(l, m, len(g), mean(g.values())) for (l, m), g in sorted(layers.items())],
    )


if __name__ == "__main__":
    main()
