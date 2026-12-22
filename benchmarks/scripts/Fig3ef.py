"""Recreate clustering curves and choose operating points from the five threshold sweeps."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data' / 'Fig3ef'


def main():
    with (DATA/'clustering.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    methods = sorted({r['method'] for r in rows})
    if len(methods)!=5 or len({(r['method'],r['threshold']) for r in rows})!=len(rows):
        raise ValueError('Check the threshold grid')
    with open('3e.csv','w',newline='') as e, open('3f.csv','w',newline='') as f:
        curve, points = csv.writer(e), csv.writer(f)
        fields = 'method threshold error_pct coverage_pct completeness_pct num_clusters'.split()
        curve.writerow(fields)
        points.writerow(['ceiling_pct']+fields)
        for method in methods:
            sweep = sorted((method,float(r['threshold']),float(r['error_rate']),
                            float(r['clustered_ratio']),100*float(r['completeness']),int(float(r['num_clusters'])))
                           for r in rows if r['method']==method)
            curve.writerows(sweep)
            for cap in [1,5]:
                best = min((p for p in sweep if p[2]<=cap),key=lambda p:(-p[3],p[2]))
                points.writerow([cap,*best])


if __name__ == '__main__':
    main()
