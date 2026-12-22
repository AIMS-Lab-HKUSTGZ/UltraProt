"""Per-spectrum scores for the seven collections shown in Fig. 3b."""
import csv
import gzip
from itertools import groupby
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'data' / 'Fig3b'
METHODS = ['ultraprot', 'prosit', 'alphapeptdeep']


def main():
    with gzip.open(DATA/'similarities.csv.gz','rt') as f, open('3b.csv','w',newline='') as out:
        w = csv.writer(out)
        w.writerow(['dataset','method','n_spectra','cosine_similarity_mean',
                    'cosine_similarity_std','spectral_angle_mean','spectral_angle_std'])
        reader = csv.reader(f)
        if next(reader) != ['dataset','spectrum_key',*METHODS]:
            raise ValueError('Unexpected columns')
        seen = set()
        for name, records in groupby(reader, key=lambda row: row[0]):
            if name in seen:
                raise ValueError('Repeated dataset block')
            seen.add(name)
            def values():
                for index, row in enumerate(records,1):
                    if int(row[1]) != index or len(row)!=5:
                        raise ValueError((name,index))
                    yield from map(float,row[2:])
            scores = np.fromiter(values(),dtype=float).reshape(-1,3)
            if not np.isfinite(scores).all() or np.max(np.abs(scores))>1.000001:
                raise ValueError(name)
            for method, cosine in zip(METHODS,scores.T):
                angle = 1-2*np.arccos(np.clip(cosine,-1,1))/np.pi
                w.writerow([name,method,len(cosine),cosine.mean(),cosine.std(ddof=1),
                            angle.mean(),angle.std(ddof=1)])
        if len(seen)!=7:
            raise ValueError('Expected seven datasets')


if __name__ == '__main__':
    main()
