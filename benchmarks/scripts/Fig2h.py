import csv
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data' / Path(__file__).stem

def read(name):
    with (DATA / name).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)

def write(name, fields, rows):
    with Path(name + '.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


def main():
    groups = defaultdict(list)
    for r in read('2h_histograms.csv'):
        if r['method'] in ('UltraProt','DeepSearch'):
            groups[r['method']].append(r)
    rows = []
    for m,records in groups.items():
        low = min(float(r['left']) for r in records)
        width = max(float(r['right']) for r in records)-low
        for r in records:
            category = {'True':'decoy','False':'target'}[r['is_decoy']]
            l,u = ((float(r[k])-low)/width for k in ('left','right'))
            rows.append((m,r['length_min'],r['length_max'],category,l,u,r['count']))
    write('2h','method length_min length_max class scaled_left scaled_right count',rows)

if __name__ == '__main__':
    main()
