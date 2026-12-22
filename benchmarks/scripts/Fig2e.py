import csv
import json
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
    values = {}
    best = defaultdict(float)
    for r in read('2e_radar_counts.csv'):
        m,e = r['method'],r['enzyme']
        values[m,e] = int(r['hits'])/int(r['n'])
        best[e] = max(best[e],values[m,e])
    write('2e_radar','method enzyme recall radius',
          ((m,e,v,v/best[e]) for (m,e),v in sorted(values.items())))
    groups = defaultdict(list)
    for r in json.loads((DATA/'2e_heavy_chain_histograms.json').read_text()):
        g = 'trypsin' if r['enzyme']=='Trypsin' else 'other'
        groups[r['method'],g].append(r)
    rows = []
    for (m,g),records in groups.items():
        n = sum(r['n'] for r in records)
        full = sum(r['peptide_correct'] for r in records)/n
        bins = [sum(v) for v in zip(*(r['aa_distribution'] for r in records))]
        if len(bins)!=101 or sum(bins)!=n:
            raise ValueError((m,g))
        rows.extend((m,g,t,n,sum(bins[t:])/n,full) for t in range(101))
    write('2e_retention','method group threshold_pct n retention full_recall',rows)

if __name__ == '__main__':
    main()
