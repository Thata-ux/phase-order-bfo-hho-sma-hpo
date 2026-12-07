"""p4_order.py — Uji permutasi urutan fase hybrid BFO-HHO-SMA (pilot Paper 4 / revisi proposal disertasi).

Pertanyaan: apakah urutan fase BFO -> HHO -> SMA memberi kinerja berbeda dari kelima urutan lain?

Desain (ditetapkan SEBELUM eksperimen):
  * Konfigurasi = HYB-IR Paper 3 (operator invarian, jadwal tetap, evaluasi ulang top-5 = 10% anggaran,
    anggaran 300, populasi 20). Yang diubah HANYA urutan fase.
  * Porsi anggaran MELEKAT PADA ALGORITMA, bukan pada posisi: BFO 30%, HHO 50%, SMA 20% dari anggaran
    pencarian (270) = 81 / 135 / 54 evaluasi di posisi mana pun. Inisialisasi populasi (20 evaluasi) dihitung
    dalam fase PERTAMA, sama seperti di Paper 3.
  * Common random numbers: semua urutan memakai indeks benih yang SAMA dengan HYB-IR Paper 3, sehingga
    populasi awal pada satu unit identik untuk keenam urutan (perbandingan berpasangan lebih tajam).
  * Elite: run_sequence Paper 3 meneruskan solusi terbaik fase sebelumnya ke fase SMA. Bila SMA berada di
    posisi pertama, tidak ada elite (perilaku bawaan kode beku; dicatat sebagai bagian dari desain).
  * Urutan B-H-S identik dengan HYB-IR Paper 3. Nilainya DIAMBIL dari unit Paper 3 (blok hyb2) setelah
    blok 'ordanchor' membuktikan bahwa menjalankan ulang ORD-BHS pada run 0 menghasilkan angka yang sama persis.

File beku Paper 3 (hybrid.py, p3core.py) TIDAK diubah; modul ini hanya mendaftarkan metode baru.
"""
import itertools
import json
import os
import time

import p3core as p3           # mendaftarkan metode Paper 3 + konteks evaluasi ulang
import core as rc             # repo Paper 2 (dibaca saja)
import hybrid

ALGOS = ('BFO', 'HHO', 'SMA')
SHARE = {'BFO': 0.30, 'HHO': 0.50, 'SMA': 0.20}          # porsi per ALGORITMA (sama dengan 30/50/20 Paper 3)
REF_ORDER = ('BFO', 'HHO', 'SMA')


def code(order):
    return 'ORD-' + ''.join(a[0] for a in order)          # ('HHO','BFO','SMA') -> 'ORD-HBS'


ORDERS = list(itertools.permutations(ALGOS))              # 6 urutan
REF = code(REF_ORDER)                                     # 'ORD-BHS'
ALT = [code(o) for o in ORDERS if o != REF_ORDER]         # 5 urutan alternatif


def _make(order):
    fr = tuple(SHARE[a] for a in order)
    return lambda o, r, n, t: hybrid.run_sequence(o, r, n, t, D=rc.D, order=order, invariant=True,
                                                  schedule='fixed', fracs=fr, reeval=p3.ctx_reeval,
                                                  reeval_frac=p3.REEVAL_FRAC, reeval_topk=p3.REEVAL_TOPK)


for _o in ORDERS:
    rc.ALL_METHODS[code(_o)] = _make(_o)
    rc.RNG_INDEX[code(_o)] = rc.RNG_INDEX['HYB-IR']       # common random numbers (lihat docstring)

BLOCKS = {
    'ordanchor': [(REF, REF, 'lin')],                      # run 0 saja: harus identik dengan HYB-IR Paper 3
    'order':     [(c, c, 'lin') for c in ALT],             # 5 urutan alternatif, semua run
    'orderref':  [(REF, REF, 'lin')],                      # opsional (P4_RUN_BHS=1): B-H-S dijalankan sendiri
}


def make_jobs(blocks, units, **extra):
    jobs = []
    for b in blocks:
        for ds, ir, r in units:
            if b == 'ordanchor' and r != 0:
                continue
            jobs.append(dict(block=b, arms=BLOCKS[b], ds=ds, ir=ir, run=r, include_default=False, **extra))
    return jobs


def _job(j, out_dir):                                      # level modul → worker loky ikut mengimpor p4_order
    r = rc.run_block(out_dir=out_dir, verbose=False, **j)
    return r['unit'], r['runtime_sec']


def job_path(j, out_dir):
    return os.path.join(out_dir, 'units', rc.block_uid(j['block'], j['ds'], j['ir'], j['run']) + '.json')


def run_jobs(jobs, out_dir, n_workers=1, deadline_hours=None):
    todo = [j for j in jobs if not os.path.exists(job_path(j, out_dir))]
    print(f'{len(jobs)} pekerjaan, {len(jobs) - len(todo)} sudah ada checkpoint, {len(todo)} dijalankan dengan '
          f'{n_workers} worker' + (f'; tidak memulai pekerjaan baru setelah {deadline_hours} jam' if deadline_hours else ''),
          flush=True)
    t0 = time.time()

    def _open():
        for j in todo:
            if deadline_hours and (time.time() - t0) / 3600 > deadline_hours:
                continue
            yield j

    if n_workers <= 1:
        for i, j in enumerate(_open(), 1):
            print(f"[{i}/{len(todo)}] {rc.block_uid(j['block'], j['ds'], j['ir'], j['run'])}", flush=True)
            rc.run_block(out_dir=out_dir, **j)
    else:
        from joblib import Parallel, delayed
        done = 0
        for uid, sec in Parallel(n_jobs=n_workers, backend='loky', return_as='generator_unordered',
                                 pre_dispatch='n_jobs')(delayed(_job)(j, out_dir) for j in _open()):
            done += 1
            print(f'✅ [{done}/{len(todo)}] {uid}  {sec / 60:.1f} mnt | total {(time.time() - t0) / 60:.1f} mnt',
                  flush=True)
    left = sum(not os.path.exists(job_path(j, out_dir)) for j in jobs)
    print(f'Selesai dalam {(time.time() - t0) / 60:.1f} menit. Sisa: {left}'
          + (' → jalankan versi berikutnya dengan output ini sebagai Input' if left else ' → SEMUA SELESAI'), flush=True)
    return left


# ------------------------------------------------------------------ pemeriksaan
def check_frozen(src_dir, frozen_json):
    """SHA-256 hybrid.py & p3core.py harus sama dengan FROZEN_DESIGN.json Paper 3."""
    import hashlib
    spec = json.load(open(frozen_json))['sha256']
    ok = True
    for rel in ('src/hybrid.py', 'src/p3core.py'):
        h = hashlib.sha256(open(os.path.join(src_dir, os.path.basename(rel)), 'rb').read()).hexdigest()
        same = h == spec[rel]
        ok &= same
        print(f'  {rel}: {"SAMA ✅" if same else "BERBEDA ❌"}')
    return ok


def check_anchor(out_dir, p3_units_dir, tol=1e-12):
    """ORD-BHS (blok ordanchor, run 0) vs HYB-IR Paper 3 (blok hyb2): skor harus identik."""
    rows, missing = [], 0
    for f in sorted(os.listdir(os.path.join(out_dir, 'units'))):
        if not f.endswith('__ordanchor.json'):          # abaikan file biner (.npz) di folder yang sama
            continue
        a = json.load(open(os.path.join(out_dir, 'units', f)))['arms'][REF]
        ref_f = os.path.join(p3_units_dir, f.replace('__ordanchor', '__hyb2'))
        if not os.path.exists(ref_f):
            print('  ⚠️ unit Paper 3 tidak ada:', os.path.basename(ref_f)); missing += 1
            continue
        b = json.load(open(ref_f))['arms']['HYB-IR']
        rows.append(max(abs(a[k] - b[k]) for k in ('best_cv_wf1', 'reeval_cv_wf1', 'ho_wf1')))
    same = sum(d <= tol for d in rows)
    print(f'Cek anchor ORD-BHS vs HYB-IR Paper 3: {same}/{len(rows)} unit identik, {missing} tanpa pembanding '
          f'(selisih maks {max(rows, default=0):.2e})')
    return len(rows) > 0 and same == len(rows) and missing == 0


print(f'p4_order siap ✅  urutan: {[code(o) for o in ORDERS]} | porsi per algoritma: {SHARE}')
