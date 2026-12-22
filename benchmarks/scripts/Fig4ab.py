import csv
from pathlib import Path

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
    runs = read("experiments")
    if len({r["run_id"] for r in runs}) != len(runs):
        raise ValueError("Duplicated run")
    groups = sorted({r["condition"] for r in runs})
    counts = []
    for group in groups + ["Total"]:
        selected = [r for r in runs if group == "Total" or r["condition"] == group]
        counts.append(
            (
                group,
                len(selected),
                len({(r["condition"], r["biological_unit_id"]) for r in selected}),
            )
        )
    write("4a", "condition runs biological_units", counts)
    cells = read("intersections")
    methods = ["UltraProt+", "UltraProt", "MSFragger", "Sage"]
    totals = []
    for m in methods:
        selected = [r for r in cells if r[m] == "1"]
        totals.append(
            (
                m,
                sum(int(r["count"]) for r in selected),
                sum(
                    int(r["count"])
                    for r in selected
                    if sum(int(r[k]) for k in methods) == 1
                ),
            )
        )
    write("4b", "method total exclusive", totals)
    write(
        "4b_intersections",
        "membership count fraction",
        [
            (
                "|".join(m for m in methods if r[m] == "1"),
                r["count"],
                int(r["count"]) / sum(int(x["count"]) for x in cells),
            )
            for r in cells
        ],
    )


if __name__ == "__main__":
    main()
