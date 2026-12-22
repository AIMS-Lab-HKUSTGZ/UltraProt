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
    total = Counter()
    hits = Counter()
    peptides = defaultdict(set)
    eligible = defaultdict(set)
    with gzip.open(DATA / "agreement.csv.gz", "rt") as f:
        reader = csv.reader(f)
        if next(reader) != [
            "patient",
            "reference",
            "spectrum_key",
            "peptide_key",
            "ultraprot_hit",
            "casanovo_hit",
        ]:
            raise ValueError("Unexpected columns")
        for patient, engine, scan, pep, u, c in reader:
            if u not in ("0", "1") or c not in ("0", "1"):
                raise ValueError((engine, scan))
            for p in [patient, "All"]:
                total[engine, p] += 1
                eligible[engine, p].add(pep)
                for m, bit in [("UltraProt", u), ("Casanovo", c)]:
                    if bit == "1":
                        hits[engine, p, m] += 1
                        peptides[engine, p, m].add(pep)
    rows = [
        (e, p, m, n, len(eligible[e, p]), hits[e, p, m], len(peptides[e, p, m]))
        for (e, p), n in sorted(total.items())
        for m in ["UltraProt", "Casanovo"]
    ]
    for suffix, all_patients in [("patient", False), ("cohort", True)]:
        write(
            "5c_" + suffix,
            "engine patient method eligible_psms eligible_peptides matched_psms matched_peptides",
            [r for r in rows if (r[1] == "All") == all_patients],
        )


if __name__ == "__main__":
    main()
