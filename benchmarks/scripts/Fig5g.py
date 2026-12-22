import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parents[1] / "data" / Path(__file__).stem


def write(name, fields, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def read(name):
    with (DATA / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def wilcoxon(values):
    seq = sorted(values, key=abs)
    if 0 in seq or len(set(map(abs, seq))) != len(seq):
        raise ValueError("Expected nonzero differences without tied magnitudes")
    w = sum(i for i, v in enumerate(seq, 1) if v > 0)
    distribution = [1]
    for i in range(1, len(seq) + 1):
        distribution.extend([0] * i)
        for k in range(len(distribution) - 1, i - 1, -1):
            distribution[k] += distribution[k - i]
    tail = min(w, len(distribution) - 1 - w)
    return w, min(1, 2 * sum(distribution[: tail + 1]) / 2 ** len(seq))


def main():
    with gzip.open(DATA / "protein_prevalence.csv.gz", "rt") as f:
        proteins = []
        for r in csv.DictReader(f):
            t, a, b, none = [
                int(r[k]) for k in ["tumor_only", "adjacent_only", "both", "neither"]
            ]
            n = t + a + b + none
            if n != 49 or none == n:
                raise ValueError(r["accession"])
            proteins.append(
                (
                    r["accession"],
                    r["gene"],
                    r["marker"],
                    100 * (t + b) / n,
                    100 * (a + b) / n,
                    100 * (t - a) / n,
                    t - a,
                )
            )
    freq = Counter(x[-1] for x in proteins)
    pct = {}
    count = 0
    for v, n in sorted(freq.items()):
        pct[v] = 100 * (count + (n + 1) / 2) / len(proteins)
        count += n
    write(
        "5g_prevalence",
        "accession gene marker tumor_pct adjacent_pct delta_pp net_pairs global_percentile",
        [(*row, pct[row[-1]]) for row in proteins],
    )
    write(
        "5g_global",
        "n median_difference_pp",
        [(len(proteins), median(row[-2] for row in proteins))],
    )
    ratios = defaultdict(list)
    points = []
    for r in read("paired_abundance"):
        t, a = float(r["tumor_abundance"]), float(r["adjacent_abundance"])
        if min(t, a) > 0:
            v = math.log2(t / a)
            ratios[r["gene"]].append(v)
            points.append((r["gene"], r["biological_unit_id"], v))
    write("5g_ratios", "gene unit log2_ratio", points)
    boxes = []
    for gene, v in sorted(ratios.items()):
        lo, mid, hi = (
            quantiles(v, n=4, method="inclusive") if len(v) > 1 else [v[0]] * 3
        )
        inside = [x for x in v if lo - 1.5 * (hi - lo) <= x <= hi + 1.5 * (hi - lo)]
        boxes.append((gene, len(v), min(inside), lo, mid, hi, max(inside)))
    write("5g_boxes", "gene n lower_whisker q25 median q75 upper_whisker", boxes)
    delta = defaultdict(list)
    for r in read("olink_paired"):
        delta[r["gene"]].append(
            (round(float(r["tumor_npx"]) - float(r["adjacent_npx"]), 6), r["pair"])
        )
    write(
        "5g_deltas",
        "gene rank pair delta_npx",
        [
            (g, i, pair, d)
            for g, rows in delta.items()
            for i, (d, pair) in enumerate(sorted(rows), 1)
        ],
    )
    tests = []
    for g, rows in delta.items():
        values = [d for d, _ in rows]
        w, p = wilcoxon(values)
        tests.append([g, len(values), median(values), w, p])
    tests.sort(key=lambda r: r[-1])
    q = 1
    for i in reversed(range(len(tests))):
        q = min(q, tests[i][-1] * len(tests) / (i + 1))
        tests[i].append(q)
    write("5g_olink", "gene n median_delta w_plus p q", tests)
    external = []
    for r in read("external_validation"):
        for tissue in ["adjacent", "tumor"]:
            value, error = r[tissue + "_summary"].split(" +/- ")
            external.append(
                (
                    r["study"],
                    r["gene"],
                    tissue,
                    r["paired_n"],
                    value,
                    error,
                    r["summary_metric"],
                    r["units"],
                    r["p_value"],
                    r["adjusted_q_or_fdr"],
                )
            )
    write(
        "5g_reported",
        "study gene tissue pairs mean error metric units reported_p reported_fdr",
        external,
    )


if __name__ == "__main__":
    main()
