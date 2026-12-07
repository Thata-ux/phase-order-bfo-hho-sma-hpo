"""run_order.py — Uji permutasi urutan fase pada fase pengembangan Paper 3 (4 dataset, 14 kondisi × 10 run).

Urutan kerja:
  1. Pemeriksaan: versi pustaka, reproduksi XGBoost default Paper 2, data Lung, hash file beku Paper 3.
  2. Blok 'ordanchor' (ORD-BHS, run 0, 14 pekerjaan) → harus identik dengan HYB-IR Paper 3. Jika tidak, berhenti.
  3. Blok 'order' (5 urutan alternatif × 140 unit) [+ 'orderref' bila P4_RUN_BHS=1].
  4. Analisis (p4_order_analysis) — juga berjalan pada hasil parsial.

Environment variable:
  P4_TEST (1 = uji alur: 1 unit, anggaran 40, populasi 10)   P4_WORKERS (default 4)   P4_DEADLINE (jam, default 10.5)
  P4_RUN_BHS (1 = jalankan B-H-S sendiri untuk semua run)     P4_OUT (folder output)
  P3_SRC_DIR (folder src Paper 3)  P3_FROZEN (FROZEN_DESIGN.json)  P3_UNITS (results/development/units Paper 3)
  P3_ALLOW_VERSION_MISMATCH=1 (tidak disarankan)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p4_order as p4            # noqa: E402  (mengimpor p3core → core Paper 2)
import p3core as p3              # noqa: E402
import core as rc                # noqa: E402
import p4_order_analysis as an   # noqa: E402

TEST = bool(int(os.environ.get('P4_TEST', 0)))
RUN_BHS = bool(int(os.environ.get('P4_RUN_BHS', 0)))
N_WORKERS = int(os.environ.get('P4_WORKERS', 4 if rc.ON_KAGGLE else 2))
DEADLINE = float(os.environ.get('P4_DEADLINE', 10.5 if rc.ON_KAGGLE else 0)) or None
OUT = os.environ.get('P4_OUT', os.path.join(rc.default_output_base(), 'p4_order' + ('_TEST' if TEST else '')))
SRC = os.environ.get('P3_SRC_DIR', os.path.dirname(os.path.abspath(__file__)))
FROZEN = os.environ.get('P3_FROZEN')
P3_UNITS = os.environ.get('P3_UNITS')

# ---------------------------------------------------------------- pemeriksaan wajib
p3.check_versions(strict=not bool(int(os.environ.get('P3_ALLOW_VERSION_MISMATCH', 0))))
if not p3.check_reproduction():
    sys.exit('❌ Default XGBoost tidak identik dengan Paper 2 → hentikan (periksa versi pustaka / data).')
print('Hash file beku Paper 3:')
if not FROZEN or not p4.check_frozen(SRC, FROZEN):
    sys.exit('❌ hybrid.py / p3core.py tidak sama dengan FROZEN_DESIGN.json Paper 3 → hentikan.')
units = p3.dev_units()
if TEST:
    units = [('Breast', None, 0)]
if any(ds == 'Lung' for ds, _, _ in units) and not p3.check_lung_available():
    sys.exit('❌ survey_lung_cancer.csv tidak ditemukan (tambahkan dataset Lung sebagai Input).')
if any(ds == 'Lung' for ds, _, _ in units) and not p3.check_reproduction('Lung', None, 0):
    sys.exit('❌ Data Lung tidak identik dengan yang dipakai Paper 2 → pakai file Lung yang sama.')
if not RUN_BHS and not TEST and not (P3_UNITS and os.path.isdir(P3_UNITS)):
    sys.exit('❌ Unit Paper 3 (P3_UNITS) tidak ditemukan; set P4_RUN_BHS=1 untuk menjalankan B-H-S sendiri.')
extra = dict(budget=40, pop=10) if TEST else {}
print(f'Output → {OUT} | unit: {len(units)} | worker: {N_WORKERS} | B-H-S: '
      + ('dijalankan sendiri' if RUN_BHS else 'dari HYB-IR Paper 3'), flush=True)
if rc.ON_KAGGLE:
    rc.restore_checkpoints(OUT, os.path.basename(OUT))      # lanjutkan dari versi sebelumnya (output → Input)

# ---------------------------------------------------------------- 1) anchor
if not TEST:
    p4.run_jobs(p4.make_jobs(['ordanchor'], units), OUT, n_workers=N_WORKERS, deadline_hours=DEADLINE)
    if not RUN_BHS and not p4.check_anchor(OUT, P3_UNITS):
        sys.exit('❌ ORD-BHS tidak identik dengan HYB-IR Paper 3 → lingkungan berbeda; hentikan dan periksa.')

# ---------------------------------------------------------------- 2) urutan alternatif
blocks = ['order'] + (['orderref'] if RUN_BHS or TEST else [])
left = p4.run_jobs(p4.make_jobs(blocks, units, **extra), OUT, n_workers=N_WORKERS, deadline_hours=DEADLINE)

# ---------------------------------------------------------------- 3) analisis
try:
    an.analyze(OUT, P3_UNITS)
except Exception as e:                              # analisis gagal tidak boleh menggagalkan sesi
    print('⚠️  Analisis gagal (hasil eksperimen tetap tersimpan):', repr(e))
print('\nSISA PEKERJAAN:', left)
