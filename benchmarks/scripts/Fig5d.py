import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / Path(__file__).stem


def write(name, fields, rows):
    with open(name + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def main():
    with (DATA / "support.csv").open() as f:
        rows = []
        for r in csv.DictReader(f):
            n, total = int(r["supported"]), int(r["denominator"])
            if not 0 <= n <= total or total == 0:
                raise ValueError(r)
            rows.append((r["method"], r["evidence"], n, total, 100 * n / total))
    write("5d", "method evidence supported denominator percent", rows)


if __name__ == "__main__":
    main()
