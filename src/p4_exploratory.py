"""p4_exploratory.py — Analisis eksploratif (TIDAK ditetapkan sebelum eksperimen) yang dilaporkan di naskah.

  1. Urutan relatif HHO–SMA: rata-rata tiga urutan "HHO sebelum SMA" (BHS, HBS, HSB) vs tiga urutan
     "SMA sebelum HHO" (BSH, SBH, SHB), per kondisi; Wilcoxon bertanda (wF1 evaluasi ulang dan hold-out).
  2. Posisi BFO (awal/tengah/akhir), dirata-ratakan atas dua urutan sisanya; uji Friedman.

Pemakaian:  python src/p4_exploratory.py results/analysis/long_results.csv
"""
import json
import sys

import pandas as pd
from scipy import stats

HS = ['ORD-BHS', 'ORD-HBS', 'ORD-HSB']
SH = ['ORD-BSH', 'ORD-SBH', 'ORD-SHB']
POS = {'first': ['ORD-BHS', 'ORD-BSH'], 'middle': ['ORD-HBS', 'ORD-SBH'], 'last': ['ORD-HSB', 'ORD-SHB']}


def main(path):
    L = pd.read_csv(path)
    out = {}
    for metric in ('reeval_cv_wf1', 'ho_wf1'):
        C = L.groupby(['cond', 'arm'])[metric].median().unstack()
        d = C[HS].mean(axis=1) - C[SH].mean(axis=1)
        out[f'HHO_before_SMA_{metric}'] = dict(median_delta=float(d.median()), wins=int((d > 0).sum()),
                                               n=len(d), p_wilcoxon=float(stats.wilcoxon(d).pvalue))
    C = L.groupby(['cond', 'arm'])['reeval_cv_wf1'].median().unstack()
    P = pd.DataFrame({k: C[v].mean(axis=1) for k, v in POS.items()})
    out['BFO_position_reeval_cv_wf1'] = dict(medians=P.median().round(4).to_dict(),
                                             p_friedman=float(stats.friedmanchisquare(*[P[c] for c in P]).pvalue))
    print(json.dumps(out, indent=2))
    return out


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results/analysis/long_results.csv')
