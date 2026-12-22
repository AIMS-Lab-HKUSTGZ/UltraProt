import csv
from collections import Counter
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
    counts = Counter()
    exclusive = Counter()
    cells = []
    for row in read('2f_intersections.csv'):
        group = row['membership'].split('|')
        n = int(row['count'])
        cells.append((row['membership'],n))
        for method in group:
            counts[method] += n
            if len(group)==1:
                exclusive[method] += n
    write('2f_totals','method peptides exclusive',
          ((m,counts[m],exclusive[m]) for m in counts))
    write('2f_intersections','membership count',sorted(cells,key=lambda t:-t[1]))

if __name__ == '__main__':
    main()
