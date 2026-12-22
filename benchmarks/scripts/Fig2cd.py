import csv
import statistics
from collections import Counter, defaultdict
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
    groups = defaultdict(dict)
    for r in read('2c_topk_source.csv'):
        groups[r['method'], r['species']][int(r['k'])] = (int(r['hits']), int(r['n']))
    pooled = Counter()
    ranks = defaultdict(Counter)
    mrr = defaultdict(list)
    for (m, species), group in groups.items():
        n = group[1][1]
        prev = 0
        reciprocal = 0
        for k in range(1, 21):
            hits, total = group[k]
            if total != n or not prev <= hits <= n:
                raise ValueError((m, species, k))
            pooled[m, k] += hits
            ranks[m][k] += hits - prev
            reciprocal += (hits - prev) / k
            prev = hits
        ranks[m][0] += n - prev
        mrr[m].append(reciprocal / n)
    write('2c', 'method k hits n recall', (
        (m, k, hits, sum(ranks[m].values()), hits / sum(ranks[m].values()))
        for (m,k),hits in sorted(pooled.items())))
    write('2d_rank', 'method rank1 rank2_5 rank6_20 miss mrr', (
        (m,r[1],sum(r[k] for k in range(2,6)),sum(r[k] for k in range(6,21)),r[0],statistics.mean(mrr[m]))
        for m,r in ranks.items()))
    write('2d_heatmap','method cell x y dx dy n mean_aa_recall plot_mean', (
        [r[k] for k in ('method','cell','x','y','dx','dy','n')] +
        [float(r['sum_aa_recall']) / int(r['n']), r['source_mean']]
        for r in read('2d_cells.csv') if int(r['n']) >= 20))

if __name__ == '__main__':
    main()
