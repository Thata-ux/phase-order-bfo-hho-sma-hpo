# Does phase order matter in a sequential BFO–HHO–SMA hybrid?

Code, per-unit results and analysis for the paper:

> **Does Phase Order Matter? An Order-Permutation Study of a Sequential BFO–HHO–SMA Hybrid for XGBoost Hyperparameter Tuning on Small Imbalanced Cancer Data**
> Tahta Herdian Andika, Widowati, Catur Edi Widodo — Universitas Diponegoro.
> Submitted to the 2nd International Conference on Connected Intelligence for Industrial Applications (CI2A 2027).

All six orders of a three-phase relay hybrid (Bacterial Foraging Optimization, Harris Hawks Optimization,
Slime Mould Algorithm) were compared as XGBoost tuners on four public cancer datasets arranged into
14 class-composition conditions × 10 runs. Only the order differs between arms:

* **Budget attached to the algorithm, not the position:** BFO 81, HHO 135, SMA 54 search evaluations in every order
  (30/50/20% of 270), plus 30 in-budget re-evaluations (300 in total). The initial population (20) is counted in the first phase.
* **Common random numbers:** all orders start from the same initial population within a unit.
* **Same everything else:** reflection-equivariant operators, search space, fitness (5-fold CV weighted F1),
  CV partitions, preprocessing, re-evaluation and hold-out set.
* **Decision rules fixed before the runs** (see `src/p4_order_analysis.py` and the notebook).

## Main results (primary outcome: re-evaluated weighted F1, 14 conditions)

| Order | Mean rank (1 = best) |
|---|---|
| HHO → BFO → SMA (HBS) | 2.21 |
| **BFO → HHO → SMA (BHS)** | **2.57** |
| HHO → SMA → BFO (HSB) | 3.14 |
| SMA → BFO → HHO (SBH) | 3.57 |
| SMA → HHO → BFO (SHB) | 4.43 |
| BFO → SMA → HHO (BSH) | 5.07 |

* Friedman χ² = 23.92, p = 2.3 × 10⁻⁴, Kendall's W = 0.34, Nemenyi CD = 2.02.
* BHS > BSH (median Δ = 0.0045, Holm p = 0.020) and BHS > SHB (Δ = 0.0044, Holm p = 0.021); BHS vs HBS, HSB, SBH: n.s.
  No equivalence test (±0.002 wF1) was significant. **Pre-specified decision: A** (order matters; BHS in the best group).
* Exploratory (not pre-specified): orders running HHO before SMA beat those running SMA before HHO in 13/14 conditions
  (median Δ = 0.0020, Wilcoxon p < 0.001; hold-out 12/14, p = 0.004). The position of BFO had no significant effect (Friedman p = 0.15).
* MCC (p = 0.67) and the winner's curse (p = 0.18) did not differ between orders.

## Repository layout

```
src/
  p4_order.py               registers the six orders (budget per algorithm, common random numbers), anchor check
  run_order.py              runner: version/reproduction/hash checks → anchor (BHS, run 0) → 5 alternative orders → analysis
  p4_order_analysis.py      pre-specified analysis (Friedman, Nemenyi CD, Wilcoxon + TOST with Holm, decision rules, LODO)
  p4_exploratory.py         exploratory analyses reported in the paper (HHO–SMA relative order, BFO position)
  make_figs.py              Fig. 1 (mean ranks + CD) and Fig. 2 (median search trajectories)
notebooks/
  05_order_permutation_kaggle.ipynb   Kaggle notebook used for the runs (CPU, 4 workers, ~8.5 h)
results/
  units/                    one JSON per unit: 140 × "__order" (5 alternative orders) + 14 × "__ordanchor" (BHS re-run, run 0)
  reference_paper3/         BHS results (HYB-IR arm, 140 units) and single-phase exploration profiles (HHO-I, SMA-I)
                            taken from the companion study; other arms and scores removed
  analysis/                 condition medians, pairwise tables, LODO, decision (keputusan.json), exploratory_grouping.json
  run_order.log             full log of the Kaggle run (including the 14/14 anchor check)
figures/                    figures of the paper
```

## Reproducing the analysis (no re-run needed)

```bash
pip install -r requirements.txt
python src/p4_order_analysis.py results results/reference_paper3     # writes results/analysis/, prints decision A
python src/p4_exploratory.py results/analysis/long_results.csv
python src/make_figs.py results results/reference_paper3 figures
```

## Re-running the experiment

The runs build on two companion code bases that are used unchanged:

* the evaluation infrastructure (`core.py`) of
  [noise-landscape-encoding-bias-hpo-cancer](https://github.com/Thata-ux/noise-landscape-encoding-bias-hpo-cancer) (commit `2f2de0b`), and
* the hybrid implementation (`hybrid.py`, `p3core.py`) of the companion study *An encoding-invariant sequential BFO–HHO–SMA
  hybrid with re-evaluation for XGBoost hyperparameter optimization* (manuscript in preparation); its repository
  will be made public with that paper. `run_order.py` refuses to run unless both files match the SHA-256 hashes of
  the companion's frozen design.

Open `notebooks/05_order_permutation_kaggle.ipynb` on Kaggle (CPU, Internet on), add the lung cancer dataset
(`mysarahmadbhat/lung-cancer`) as input, run once with `P4_TEST = 1`, then commit with `P4_TEST = 0`.
Pinned versions: numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, scipy 1.16.3, xgboost 3.4.1 (Python 3.13).

## Data

Breast Cancer Wisconsin (Diagnostic), Cervical Cancer (Risk Factors) and Differentiated Thyroid Cancer Recurrence
(UCI Machine Learning Repository) and the lung cancer survey (Kaggle). Exact duplicates removed; label-revealing
columns excluded (Hinselmann, Schiller, Citology; thyroid Response). See the paper for the 14 conditions.

## License

MIT — see `LICENSE`.
