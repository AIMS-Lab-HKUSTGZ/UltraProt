"""Summarize replicate peak intensities and score both predictions against the median."""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data' / 'Fig3cd'


def read(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))


def main():
    rows = read('fragment_intensities.csv')
    peaks = read('background_peaks.csv')
    with open('3cd_ions.csv','w',newline='') as f, open('3cd_scores.csv','w',newline='') as g:
        ions, scores = csv.writer(f), csv.writer(g)
        ions.writerow('panel ion charge mz highlight median sd n_detected ultraprot prosit'.split())
        scores.writerow('panel sequence scans background_peaks ultraprot prosit'.split())
        for panel, n in [('c',4),('d',3)]:
            group = [r for r in rows if r['panel']==panel]
            background = [r for r in peaks if r['panel']==panel]
            if len({(r['ion'],r['charge']) for r in group})!=len(group):
                raise ValueError('Duplicate fragment')
            obs = np.array([[float(r[f'measured_{i}']) for i in range(1,n+1)] for r in group])
            med = np.median(obs,axis=1)
            sd = obs.std(axis=1,ddof=1)
            detected = (obs>0).sum(axis=1)
            for i,r in enumerate(group):
                ions.writerow([panel,r['ion'],r['charge'],r['mz'],r['highlight'],med[i],
                               sd[i],detected[i],r['ultraprot'],r['prosit']])
            values = []
            for method in ['ultraprot','prosit']:
                pred = np.array([float(r[method]) for r in group], dtype=np.float32)
                values.append(np.dot(pred,med)/(np.linalg.norm(pred)*np.linalg.norm(med)))
            scores.writerow([panel,group[0]['sequence'],n,len(background),*values])


if __name__ == '__main__':
    main()
