"""Compute Fig. 3a on the common evaluation rows. RT predictions are already calibrated."""
import csv
import gzip
from itertools import groupby
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data' / 'Fig3a'


def density(x, y):
    # Linear hexagonal lattice, gridsize 55. Match the original edge padding.
    nx, ny = 55, 31
    pad = 1e-9 * np.ptp(x)
    x0, y0 = x.min() - pad, y.min()
    dx = (x.max() + pad - x0) / nx
    dy = np.ptp(y) / ny
    u, v = (x - x0) / dx, (y - y0) / dy
    i, j = np.rint(u).astype(int), np.rint(v).astype(int)
    a, b = np.floor(u).astype(int), np.floor(v).astype(int)
    first = (u-i)**2 + 3*(v-j)**2 < (u-a-.5)**2 + 3*(v-b-.5)**2
    for row, col, mask, step, offset in [(i,j,first,ny+1,0), (a,b,~first,ny,.5)]:
        bins = np.bincount(row[mask]*step + col[mask])
        for k in np.flatnonzero(bins):
            yield x0+(k//step+offset)*dx, y0+(k%step+offset)*dy, bins[k], dx/2, dy/3


def main():
    with gzip.open(DATA/'predictions.csv.gz','rt') as f, open('3a.csv','w',newline='') as m, open('3a_density.csv','w',newline='') as d:
        metrics, cells = csv.writer(m), csv.writer(d)
        metrics.writerow('dataset method n MAE RMSE P90_AE Pearson_r'.split())
        cells.writerow('dataset x y count half_width radius_y'.split())
        for dataset, records in groupby(csv.DictReader(f), key=lambda row: row['dataset']):
            rows = list(records)
            if len({r['key'] for r in rows}) != len(rows):
                raise ValueError('Duplicate key in '+dataset)
            x = np.array([float(r['measured']) for r in rows])
            for method in ['ultraprot','prosit' if dataset.startswith('RT_') else 'IM2Deep','alphapeptdeep']:
                y = np.array([float(r[method]) for r in rows])
                err = np.abs(x-y)
                if not np.isfinite(err).all():
                    raise ValueError(dataset)
                metrics.writerow([dataset,method,len(x),err.mean(),np.sqrt(np.mean(err**2)),
                                  np.quantile(err,.9),np.corrcoef(x,y)[0,1]])
                if method == 'ultraprot':
                    cells.writerows((dataset,*cell) for cell in density(x,y))


if __name__ == '__main__':
    main()
