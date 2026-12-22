import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "data" / Path(__file__).stem


def write(name, fields, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def main():
    with (DATA / "intersections.csv").open() as f:
        cells = list(csv.DictReader(f))
    methods = [m for m in cells[0] if m != "count"]
    sets = [([m for m in methods if r[m] == "1"], int(r["count"])) for r in cells]
    write(
        "5a_intersections",
        "membership count",
        [("|".join(group), n) for group, n in sets],
    )
    write(
        "5a",
        "method total exclusive",
        [
            (m, sum(n for g, n in sets if m in g), sum(n for g, n in sets if g == [m]))
            for m in methods
        ],
    )
    groups = defaultdict(list)
    with (DATA / "regional_counts.csv").open() as f:
        for r in csv.DictReader(f):
            for k in ["psms", "peptides"]:
                groups[r["region"], r["method"], k].append(int(r[k]))
    write(
        "5b",
        "region method metric median",
        [(*k, median(v)) for k, v in sorted(groups.items())],
    )


if __name__ == "__main__":
    main()
