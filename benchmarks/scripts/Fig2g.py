import csv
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
    curves = []
    cutoff = {}
    for r in read('2g_curves.csv'):
        m,q,n,total = r['method'],float(r['q']),int(r['target_psms']),int(r['input_spectra'])
        point = m,q,n,total,100*n/total
        curves.append(point)
        if q<=0.01 and (m not in cutoff or q>cutoff[m][1]):
            cutoff[m] = point
    fields = 'method q target_psms input_spectra identification_rate_pct'
    write('2g',fields,sorted(curves))
    write('2g_at_1pct',fields,cutoff.values())

if __name__ == '__main__':
    main()
