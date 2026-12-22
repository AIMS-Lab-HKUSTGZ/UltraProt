import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / Path(__file__).stem


def write(name, fields, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def main():
    counts = Counter()
    hits = Counter()
    peptides = defaultdict(set)
    with gzip.open(DATA / "agreement.csv.gz", "rt") as f:
        reader = csv.reader(f)
        if next(reader) != [
            "reference",
            "spectrum_key",
            "q_bin",
            "peptide_key",
            "ultraprot_hit",
            "casanovo_hit",
        ]:
            raise ValueError("Unexpected columns")
        for ref, spectrum, q, key, u, c in reader:
            q = int(q)
            if q not in [1, 3, 5] or u not in ("0", "1") or c not in ("0", "1"):
                raise ValueError((ref, spectrum))
            counts[ref, q] += 1
            for m, bit in [("UltraProt de novo", u), ("Casanovo", c)]:
                if bit == "1":
                    hits[ref, m, q] += 1
                    peptides[ref, m, q].add(key)
    rows = []
    for ref in sorted({r for r, _ in counts}):
        n = 0
        for q in [1, 3, 5]:
            n += counts[ref, q]
            for m in ["UltraProt de novo", "Casanovo"]:
                bins = [t for t in [1, 3, 5] if t <= q]
                matched = sum(hits[ref, m, t] for t in bins)
                distinct = len(set.union(*(peptides[ref, m, t] for t in bins)))
                rows.append((ref, m, q / 100, n, matched, distinct, 100 * matched / n))
    write(
        "4c",
        "reference method search_psm_q eligible agreeing_spectra agreeing_peptides agreement_pct",
        rows,
    )


if __name__ == "__main__":
    main()
