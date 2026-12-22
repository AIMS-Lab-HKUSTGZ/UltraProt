import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parents[1] / "data" / Path(__file__).stem


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, fields, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def main():
    pairs = read("pair_metadata")
    units = defaultdict(dict)
    for r in read("pair_ratios"):
        d = units[r["pair_id"], r["condition"]]
        if r["biological_unit_id"] in d:
            raise ValueError("Duplicate biological replicate")
        d[r["biological_unit_id"]] = float(r["log2_ratio"])
    groups = defaultdict(list)
    protein = defaultdict(list)
    detail = []
    for r in pairs:
        key = r["pair_id"]
        a, b = [units[key, k] for k in ["ERAP1", "SPPL3"]]
        if len(a) != 3 or len(b) != 3:
            raise ValueError(key)
        delta = median(a.values()) - median(b.values())
        raw = float(r["raw_delta"])
        detail.append((key, delta, raw))
        protein[r["gene"]].append((abs(delta), abs(raw)))
        groups["all"].append(abs(delta))
        if r["same_predicted_HLA"] == "True":
            groups["same_HLA"].append(abs(delta))
            if r["same_length"] == "True":
                groups["equal_length_same_HLA"].append(abs(delta))
    write("4f_pairs", "pair_id delta raw_delta", detail)

    def cdf(values):
        return [
            (k, x, i / len(v) * 100)
            for k, v in values.items()
            for i, x in enumerate([0.0, *sorted(v)])
        ]

    write("4f_cdf", "group absolute_delta cumulative_percent", cdf(groups))
    write(
        "4f_summary",
        "group n at_least_twofold",
        [(k, len(v), sum(x >= 1 for x in v)) for k, v in groups.items()],
    )
    medians = [
        (gene, median(x[0] for x in values), median(x[1] for x in values))
        for gene, values in sorted(protein.items())
    ]
    write("4f_proteins", "gene median_abs_normalized median_abs_raw", medians)
    write(
        "4f_inset",
        "scale absolute_delta cumulative_percent",
        cdf({"Normalized": [r[1] for r in medians], "Raw": [r[2] for r in medians]}),
    )
    signals = defaultdict(list)
    shifts = defaultdict(list)
    for r in read("paired_abundance"):
        for k in ["sppl3_log2", "erap1_log2"]:
            signals[r["kind"], k].append(float(r[k]))
        shifts[r["kind"]].append(abs(float(r["erap1_log2"]) - float(r["sppl3_log2"])))
    write(
        "4f_boxes",
        "kind condition n q25 median q75 median_abs_shift",
        [
            (
                kind,
                k,
                len(v),
                *quantiles(v, n=4, method="inclusive"),
                median(shifts[kind]),
            )
            for (kind, k), v in signals.items()
        ],
    )


if __name__ == "__main__":
    main()
