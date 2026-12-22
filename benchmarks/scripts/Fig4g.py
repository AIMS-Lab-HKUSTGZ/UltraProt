import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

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
    hap = read("hap1_ratios")
    groups = defaultdict(list)
    days = set()
    for r in hap:
        groups[r["condition"]].append(float(r["log2_ratio"]))
        if r["condition"] in ("ERAP1", "SPPL3"):
            days.add(r["acquisition_date"])
    if len(days) != 1:
        raise ValueError("Check matched acquisition dates")
    med = {k: median(v) for k, v in groups.items()}
    wt = med["wt"]
    write(
        "4g_hap1",
        "condition n median_ratio_pct median_delta_log2",
        [(k, len(v), 100 * 2 ** med[k], med[k] - wt) for k, v in groups.items()],
    )
    write(
        "4g_replicates",
        "condition unit delta_log2",
        [
            (r["condition"], r["biological_unit_id"], float(r["log2_ratio"]) - wt)
            for r in hap
        ],
    )
    signals = defaultdict(list)
    for r in read("hap1_abundance"):
        signals[r["feature"], r["condition"]].append(float(r["intensity"]))
    write(
        "4g_signals",
        "feature sppl3_median erap1_median fold",
        [
            (
                k,
                median(v),
                median(signals[k, "ERAP1"]),
                median(signals[k, "ERAP1"]) / median(v),
            )
            for (k, c), v in signals.items()
            if c == "SPPL3"
        ],
    )
    a375 = defaultdict(list)
    for r in read("a375_ratios"):
        if r["log2_ratio"] != "":
            a375[r["condition"]].append(float(r["log2_ratio"]))
    pct = {k: 100 * 2 ** median(v) for k, v in a375.items()}
    write(
        "4g_a375",
        "allotype n median_ratio_pct",
        [(k, len(v), pct[k]) for k, v in a375.items()],
    )
    write(
        "4g_fold",
        "comparison fold",
        [
            ("ERAP1_vs_SPPL3", 2 ** (med["ERAP1"] - med["SPPL3"])),
            ("Allotype10_vs_2", pct["Allotype 10"] / pct["Allotype 2"]),
        ],
    )


if __name__ == "__main__":
    main()
