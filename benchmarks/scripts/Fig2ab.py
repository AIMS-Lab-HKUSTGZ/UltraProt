"""Reproduce archived Fig. 2a and 2b from ordered binary outcomes."""
import csv
import gzip
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data' / Path(__file__).stem

def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)

def panel(group, cutoffs, stream):
    n = int(group["n"])
    method, species = group["method"], group["species"]
    if method == "XuanjiNovo":
        points = [(k, k / n) for k in cutoffs[species]]
    else:
        points = [(int(n * (i / 100)), i / 100) for i in range(1, 101)]
    thresholds = dict(points)
    if len(thresholds) != 100 or points[-1][0] != n:
        raise ValueError(f"Check cutoffs for {group['group']}")
    hits = 0
    row = 0
    curve = []
    for row in range(1, n + 1):
        key, bit = stream.readline().rstrip().split(",")
        if not key.startswith(group["group"] + "_") or bit not in ("0", "1"):
            raise ValueError(f"Invalid entry: {group['group']} row {row}")
        hits += bit == "1"
        if row in thresholds:
            curve.append((method, species, thresholds[row], row, hits, hits / row))
    if row != n or len(curve) != len(points):
        raise ValueError(f"Incomplete input: {group['group']}")
    return curve, (method, species, n, hits, hits / n)

def main():
    groups = list(read("provenance/files.csv"))
    if len({(g["method"],g["species"]) for g in groups}) != 54 or len(groups) != 54:
        raise ValueError("Expected all 54 groups")
    cutoffs = {}
    for r in read("xuanji_cutoffs.csv"):
        cutoffs.setdefault(r["species"], []).append(int(r["retained"]))
    a, b = [], []
    path = ROOT / "spectra.csv.gz"
    expected = (ROOT / "provenance/spectra.sha256").read_text().split()[0]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"File changed: {path}")
    with gzip.open(path, "rt", encoding="ascii") as stream:
        if stream.readline().strip() != "spectrum_key,hit":
            raise ValueError("Unexpected columns")
        for g in groups:
            curve, end = panel(g, cutoffs, stream)
            a.extend(curve)
            b.append(end)
        if stream.readline():
            raise ValueError("Unexpected trailing rows")
    for name, columns, values in [
        ("2a", ["method","species","coverage","retained","hits","recall"], a),
        ("2b", ["method","species","n","hits","recall"], b),
    ]:
        with (Path.cwd() / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(values)
    print(f"2a: {len(a)} points, 2b: {len(b)} bars")

if __name__ == "__main__":
    main()
