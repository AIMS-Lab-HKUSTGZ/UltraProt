import csv
import statistics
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
    pairs = []
    for r in read('2i_pairs.csv'):
        n = float(r['input_spectra'])
        a,b = (100*int(r[k])/n for k in ('native_psms','plus_psms'))
        c,d = (int(r[k]) for k in ('native_distinct_peptides','plus_distinct_peptides'))
        pairs.append((r['source_run'],r['species'],a,b,b-a,c,d,d-c))
    write('2i_pairs','source_run species native_pct plus_pct gain_pp native_peptides plus_peptides peptide_gain',pairs)
    write('2i_summary','runs improved_psms improved_peptides median_gain_pp mean_native_pct mean_plus_pct',[
        (len(pairs),sum(x[4]>0 for x in pairs),sum(x[7]>0 for x in pairs),
         statistics.median(x[4] for x in pairs),statistics.mean(x[2] for x in pairs),statistics.mean(x[3] for x in pairs))])
    write('2i_timing','method minutes',((r['method'],float(r['wall_seconds'])/60)
          for r in read('2i_timing.csv')))

if __name__ == '__main__':
    main()
