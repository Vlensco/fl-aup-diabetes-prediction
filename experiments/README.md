# Experiments of the article

This folder contains everything needed to reproduce the tables and figures of the revised manuscript.
The original Flask/TensorFlow prototype in the repository root is unchanged.

## Why a simulator

The reviewers asked for 10-seed statistics, 5–20 hospitals, formal DP accounting, extra baselines, and several
ablations (about 130 configurations). Running each of them through the HTTP prototype was not feasible, so
`flsim.py` re-implements the same protocol in one process:

* MLP 15-64-32-1, ReLU, dropout 0.2/0.1, Glorot-uniform initialisation, sigmoid output
* Keras-style Adam (lr 1e-3, eps 1e-7) whose state persists on each client across rounds
* one local epoch per round, batch 64, 50 rounds, FedAvg weighted by real records
* best round by validation F1 at 0.5, threshold chosen on validation, test set used once

Several seeds of one configuration are trained at the same time as a batch of independent models.
The simulator reproduces the prototype (STATIC test F1 0.8070 ± 0.0023 over 10 seeds vs. 0.8058 ± 0.0025 over 5 seeds).

## Methods implemented (`priv` / `alg` in the configs)

| key | method |
|---|---|
| `none` | STATIC (FedAvg, no protection) |
| `fup`, `aup` | heuristic fixed / adaptive update perturbation of the first version (no formal guarantee) |
| `cldp`, `cldp_ac` | client-level DP-FedAvg, fixed or adaptive clipping (Andrew et al.) |
| `recdp`, `recdp_ac` | record-level DP-SGD inside each hospital, fixed bound or private adaptive bound (FL-AUP-DP) |
| `alg=fedprox`, `alg=scaffold` | FedProx (mu = 0.01) and SCAFFOLD |

Privacy accounting uses the RDP accountant of Google's `dp-accounting` package (sampled Gaussian mechanism, delta = 1e-5).

## Files

| file | purpose |
|---|---|
| `fldata.py` | split identical to `Data_Preparation_Revised.ipynb`; federated / local normalisation; label-skew, Dirichlet, and age-shift partitions |
| `flsim.py` | simulator (`python flsim.py --configs cfg/g12.json --out results`) |
| `cfg/g12.json`, `cfg/rest.json` | all configurations used in the paper |
| `analysis.py` | metrics, bootstrap CIs, paired/TOST tests, calibration, membership inference |
| `recon.py` | analytic gradient-reconstruction attack |
| `descriptive.py` | Table S8 (descriptive statistics, tests, SMD) |
| `build_nhanes.py` | external validation set from NHANES 2017–2018 (public CDC files) |
| `make_results.py` | all tables (`tables/*.csv`) and `tables/summary.json` |
| `make_figs.py`, `fig1.py` | all figures (600 dpi, `figs/`) |
| `results/*.json` | run-level results: configuration, per-round history, selected rounds and thresholds, epsilon |
| `tables/per_seed_metrics.csv` | test metrics of every seed of every configuration |

The `results/*.npz` files with predicted probabilities (about 1 MB each) are not stored in git; running the
configurations regenerates them deterministically.

## Reproduce

Place `diabetes_prediction_dataset.csv` (Kaggle, see the main README) in this folder first.


```bash
pip install numpy pandas scikit-learn imbalanced-learn scipy matplotlib dp-accounting
python flsim.py --configs cfg/g12.json --out results      # main + baselines (10 seeds)
python flsim.py --configs cfg/rest.json --out results     # all other experiments
python recon.py && python descriptive.py
python build_nhanes.py <folder with NHANES XPT files>
python make_results.py && python make_figs.py && python fig1.py
```

## Multi-source federation with secondary data

`multisource.py` federates the Kaggle data with two independent NHANES cycles (2017–2018 and 2021–2023;
build them with `build_nhanes.py <folder> J nhanes1718.csv` and `build_nhanes.py <folder> L nhanes2123.csv`)
using the five shared variables. It runs K = 3/5/10/20 federations, a centralized reference, local-only models,
and leave-one-source-out runs (5 seeds each) and writes per-source metrics, including site-specific thresholds,
to `results_ms/`. `fig_ms.py` redraws Fig. S3 with these federations.

## Figure numbers in the article

File names keep the order in which the scripts write them. They correspond to the article as follows:

| file in `figs/` | article | script |
|---|---|---|
| `fig1_architecture.png` | Fig. 1 | `fig1.py` |
| `fig6_clipping.png` | Fig. 2 | `make_figs.py` |
| `fig2_client_distribution.png` | Fig. S1 | `make_figs.py` |
| `fig5_convergence.png` | Fig. S2 | `make_figs.py` |
| `fig9_multiclient.png` | Fig. S3 | `fig_ms.py` |
| `fig3_threshold_sweep.png` | Fig. S4 | `make_figs.py` |
| `fig4_roc_pr.png` | Fig. S5 | `make_figs.py` |
| `fig8_calibration.png` | Fig. S6 | `make_figs.py` |
| `fig7_privacy_utility.png` | Fig. S7 | `make_figs.py` |
