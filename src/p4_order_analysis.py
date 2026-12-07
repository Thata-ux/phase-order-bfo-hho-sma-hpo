"""p4_order_analysis.py — Analisis uji permutasi urutan fase (rencana analisis ditetapkan SEBELUM eksperimen).

Bisa dijalankan pada hasil parsial dan tidak membutuhkan repo Paper 2 (hanya numpy, pandas, scipy):
    python p4_order_analysis.py <out_dir> <p3_units_dir>

RENCANA ANALISIS (tidak diubah setelah hasil tersedia)
  Unit inferensi : KONDISI (14 kondisi; median atas run per kondisi), seperti Paper 2 dan Paper 3.
  Metrik utama   : reeval_cv_wf1 (wF1 evaluasi ulang pada partisi CV baru). Sekunder: ho_wf1, reeval_cv_mcc,
                   winners_curse, final_real_frac_at_lower, xpl_mean, evals_to_95pct.
  Uji global     : Friedman atas 6 urutan (14 kondisi), Kendall W, peringkat rata-rata, CD Nemenyi (alpha 0,05).
  Uji berpasangan: ORD-BHS vs tiap urutan lain (5 pasang, keluarga Holm):
                   Wilcoxon dua sisi (beda) dan TOST Wilcoxon dengan margin ±0,002 wF1 (ekuivalensi; margin sama
                   dengan Paper 3). Δ = BHS − urutan lain (positif = BHS lebih baik).
  Aturan keputusan (metrik utama, dievaluasi berurutan):
    D  Ada urutan lain yang lebih baik secara bermakna dari BHS (Holm p < 0,05, Δ < 0)
         → desain urutan perlu ditinjau sebelum proposal dikunci.
    A  Friedman p < 0,05, peringkat BHS dalam CD dari peringkat terbaik, dan BHS lebih baik bermakna dari
       sedikitnya satu urutan → urutan berpengaruh; BHS termasuk kelompok terbaik (klaim urutan boleh dibawa
       ke konfirmasi Paper 4).
    B  Kelima TOST bermakna (Holm p < 0,05) → kinerja TIDAK SENSITIF terhadap urutan dalam margin ±0,002;
       urutan tidak diklaim sebagai sumber kinerja.
    C  Selain itu → tidak terbukti berbeda dan tidak terbukti ekuivalen (inkonklusif); laporkan apa adanya.
  Pelengkap      : leave-one-dataset-out, pemeriksaan porsi evaluasi per algoritma, profil eksplorasi
                   (XPL%, Hussain et al. 2019) per urutan dan per komponen tunggal (HHO-I, SMA-I dari Paper 3).
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

ALPHA, MARGIN, N_BOOT = 0.05, 0.002, 4000
PRIMARY = 'reeval_cv_wf1'
REF = 'ORD-BHS'
ORDERS = ['ORD-BHS', 'ORD-BSH', 'ORD-HBS', 'ORD-HSB', 'ORD-SBH', 'ORD-SHB']
LOWER_IS_BETTER = {'winners_curse', 'final_real_frac_at_lower', 'evals_to_95pct'}
SCORE = ['reeval_cv_wf1', 'ho_wf1', 'reeval_cv_mcc', 'winners_curse']
BEHAV = ['xpl_mean', 'xpl_auc', 'evals_to_95pct', 'final_real_frac_at_lower']
_FN = re.compile(r'^(?P<cond>.+)_cv5x1_run(?P<run>\d+)__(?P<block>[^.]+)\.json$')


# ------------------------------------------------------------------ pemuatan
def _rows(path, arms, rename=None):
    m = _FN.match(os.path.basename(path))
    if not m:
        return []
    j = json.load(open(path))
    out = []
    for a, v in j.get('arms', {}).items():
        if a not in arms or not isinstance(v, dict):
            continue
        b = v.get('behavior', {})
        r = dict(cond=m['cond'], dataset=m['cond'].split('_IR')[0], run=int(m['run']),
                 unit=f"{m['cond']}_run{int(m['run']):02d}", arm=(rename or {}).get(a, a))
        for k in SCORE:
            r[k] = v.get(k)
        for k in BEHAV:
            r[k] = b.get(k, v.get(k))
        for alg in ('BFO', 'HHO', 'SMA'):
            r[f'evals_{alg}'] = b.get(f'hyb_{alg}_evals')
        out.append(r)
    return out


def load(out_dir, p3_units_dir=None):
    rows = []
    for f in glob.glob(os.path.join(out_dir, 'units', '*__order.json')):
        rows += _rows(f, ORDERS)
    own_ref = glob.glob(os.path.join(out_dir, 'units', '*__orderref.json'))
    if own_ref:                                                     # B-H-S dijalankan sendiri (P4_RUN_BHS=1)
        for f in own_ref:
            rows += _rows(f, [REF])
        src = 'orderref (dijalankan ulang)'
    else:                                                           # B-H-S = HYB-IR Paper 3 (setelah cek anchor)
        for f in glob.glob(os.path.join(p3_units_dir or '', '*__hyb2.json')):
            rows += _rows(f, ['HYB-IR'], rename={'HYB-IR': REF})
        src = 'HYB-IR Paper 3 (blok hyb2)'
    comp = []
    for f in glob.glob(os.path.join(p3_units_dir or '', '*__comp.json')):
        comp += _rows(f, ['HHO-I', 'SMA-I'])
    L = pd.DataFrame(rows)
    if len(L):                                                      # hanya unit yang punya ke-6 urutan
        have = L.groupby('unit')['arm'].nunique()
        L = L[L.unit.isin(have[have == len(ORDERS)].index)].copy()
    return L, pd.DataFrame(comp), src


# ------------------------------------------------------------------ statistik
def _holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    adj = np.empty(n); run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (n - i) * p[k])); adj[k] = run
    return adj


def _wil(x, alternative='two-sided'):
    x = np.asarray(x, float)
    if np.allclose(x, 0):
        return 1.0
    try:
        return float(stats.wilcoxon(x, alternative=alternative).pvalue)
    except ValueError:
        return 1.0


def _boot_ci(x, rng):
    x = np.asarray(x, float)
    b = np.median(rng.choice(x, (N_BOOT, len(x)), replace=True), axis=1)
    return np.percentile(b, [2.5, 97.5])


def cond_table(L, metric):
    return L.groupby(['cond', 'arm'])[metric].median().unstack('arm').reindex(columns=ORDERS).dropna()


def global_test(C, metric):
    sign = -1 if metric in LOWER_IS_BETTER else 1
    N, k = C.shape
    ranks = (-sign * C).rank(axis=1, method='average')              # 1 = terbaik
    mr = ranks.mean()
    if N < 2:
        return dict(N=N), mr
    chi, p = stats.friedmanchisquare(*[C[c].values for c in C.columns])
    q = stats.studentized_range.ppf(1 - ALPHA, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    return dict(N=N, k=k, friedman_chi2=chi, friedman_p=p, kendall_W=chi / (N * (k - 1)), nemenyi_CD=cd), mr


def pairwise(C, metric, rng):
    sign = -1 if metric in LOWER_IS_BETTER else 1
    out = []
    for alt in ORDERS[1:]:
        d = sign * (C[REF] - C[alt]).values                         # positif = BHS lebih baik
        lo, hi = _boot_ci(d, rng)
        r = dict(pair=f'{REF} vs {alt}', median_delta=np.median(d), ci_lo=lo, ci_hi=hi,
                 wins=int((d > 0).sum()), losses=int((d < 0).sum()), p_diff=_wil(d))
        if metric in ('reeval_cv_wf1', 'ho_wf1'):
            r['p_tost'] = max(_wil(d + MARGIN, 'greater'), _wil(d - MARGIN, 'less'))
        out.append(r)
    T = pd.DataFrame(out)
    T['p_diff_holm'] = _holm(T['p_diff'])
    if 'p_tost' in T:
        T['p_tost_holm'] = _holm(T['p_tost'])
    return T


def decide(G, mr, T):
    if 'friedman_p' not in G:
        return 'BELUM', 'data belum cukup'
    worse = T[(T.p_diff_holm < ALPHA) & (T.median_delta < 0)]
    if len(worse):
        return 'D', ('Urutan lain lebih baik bermakna dari BHS: ' + ', '.join(worse.pair.str.split(' vs ').str[1])
                     + ' → tinjau desain urutan sebelum proposal dikunci.')
    better = T[(T.p_diff_holm < ALPHA) & (T.median_delta > 0)]
    if G['friedman_p'] < ALPHA and mr[REF] - mr.min() <= G['nemenyi_CD'] and len(better):
        return 'A', ('Urutan berpengaruh (Friedman p = %.3g); BHS dalam kelompok terbaik dan lebih baik bermakna dari %s '
                     '→ klaim urutan boleh dibawa ke konfirmasi Paper 4.' % (G['friedman_p'], ', '.join(
                         better.pair.str.split(' vs ').str[1])))
    if 'p_tost_holm' in T and (T.p_tost_holm < ALPHA).all():
        return 'B', ('BHS ekuivalen dengan kelima urutan lain dalam ±%.3f wF1 → kinerja tidak sensitif terhadap urutan; '
                     'urutan tidak diklaim sebagai sumber kinerja.' % MARGIN)
    return 'C', ('Tidak terbukti berbeda dan tidak terbukti ekuivalen (Friedman p = %.3g) → inkonklusif; '
                 'laporkan apa adanya.' % G['friedman_p'])


def lodo(L, metric):
    out = []
    for ds in sorted(L.dataset.unique()):
        C = cond_table(L[L.dataset != ds], metric)
        if len(C) < 2:                                  # hasil parsial / uji alur: belum cukup kondisi
            continue
        G, mr = global_test(C, metric)
        sign = -1 if metric in LOWER_IS_BETTER else 1
        r = dict(tanpa_dataset=ds, N=G.get('N'), friedman_p=G.get('friedman_p'), rank_BHS=mr.get(REF),
                 rank_terbaik=mr.idxmin())
        for alt in ORDERS[1:]:
            r[f'dmed_vs_{alt}'] = float(np.median(sign * (C[REF] - C[alt]))) if len(C) else np.nan
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ utama
def analyze(out_dir, p3_units_dir=None, save=True, verbose=True):
    rng = np.random.default_rng(20261204)
    L, comp, src = load(out_dir, p3_units_dir)
    adir = os.path.join(out_dir, 'analysis'); os.makedirs(adir, exist_ok=True)
    if not len(L):
        print('Belum ada unit lengkap (ke-6 urutan) untuk dianalisis.'); return None
    res = {'sumber_BHS': src, 'unit_lengkap': int(L.unit.nunique()), 'kondisi': int(L.cond.nunique())}
    tabs = {}
    for metric in SCORE + BEHAV:
        if L[metric].isna().all():
            continue
        C = cond_table(L, metric)
        G, mr = global_test(C, metric)
        T = pairwise(C, metric, rng) if len(C) >= 2 else pd.DataFrame()
        tabs[metric] = (C, G, mr, T)
        if save:
            C.to_csv(os.path.join(adir, f'cond_medians_{metric}.csv'))
            T.to_csv(os.path.join(adir, f'pairwise_BHS_{metric}.csv'), index=False)
        res[metric] = dict(global_={k: float(v) for k, v in G.items()}, mean_rank=mr.round(3).to_dict())
    C, G, mr, T = tabs[PRIMARY]
    keputusan, alasan = decide(G, mr, T)
    res['keputusan'], res['alasan'] = keputusan, alasan

    # pelengkap
    LD = lodo(L, PRIMARY)
    ev = L.groupby('arm')[['evals_BFO', 'evals_HHO', 'evals_SMA']].median().reindex(ORDERS)
    desc = L.groupby('arm')[SCORE + BEHAV].median().reindex(ORDERS)
    prof = None
    if len(comp):
        P = comp.pivot_table(index='unit', columns='arm', values='xpl_mean').dropna()
        prof = dict(n=len(P), HHO_I_xpl_mean=float(comp[comp.arm == 'HHO-I'].xpl_mean.median()),
                    SMA_I_xpl_mean=float(comp[comp.arm == 'SMA-I'].xpl_mean.median()),
                    HHO_I_lebih_eksploratif=int((P['HHO-I'] > P['SMA-I']).sum()),
                    p_wilcoxon=_wil((P['HHO-I'] - P['SMA-I']).values))
        res['profil_komponen'] = prof
    if save:
        LD.to_csv(os.path.join(adir, 'lodo_primary.csv'), index=False)
        ev.to_csv(os.path.join(adir, 'evals_per_algoritma.csv'))
        desc.to_csv(os.path.join(adir, 'deskriptif_per_urutan.csv'))
        L.to_csv(os.path.join(adir, 'long_results.csv'), index=False)
        json.dump(res, open(os.path.join(adir, 'keputusan.json'), 'w'), indent=2, default=float)

    if verbose:
        pd.set_option('display.width', 160); pd.set_option('display.max_columns', 20)
        print(f"\n=== UJI URUTAN FASE — {res['unit_lengkap']} unit lengkap, {res['kondisi']} kondisi | BHS: {src}")
        print('\nPorsi evaluasi per algoritma (median; harus BFO 81 / HHO 135 / SMA 54 di semua urutan):')
        print(ev.to_string())
        print(f'\n[{PRIMARY}] Friedman: ' + ', '.join(f'{k} = {v:.4g}' for k, v in G.items()))
        print('Peringkat rata-rata (1 = terbaik):', mr.round(2).to_dict())
        print(T.round(4).to_string(index=False))
        print('\nDeskriptif per urutan (median unit):')
        print(desc.round(4).to_string())
        print('\nLeave-one-dataset-out (metrik utama):')
        print(LD.round(4).to_string(index=False))
        if prof:
            print('\nProfil komponen invarian (Paper 3):', {k: round(v, 4) if isinstance(v, float) else v
                                                         for k, v in prof.items()})
        print(f'\n>>> KEPUTUSAN {keputusan}: {alasan}')
    return res


if __name__ == '__main__':
    analyze(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
