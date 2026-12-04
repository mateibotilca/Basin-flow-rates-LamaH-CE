# IC3 H7 - mini digital twin for 48 h flood alerting (LamaH-CE, daily)

Decision supported: the duty hydrologist issues a flood warning when the discharge
forecast for day t+2 exceeds the alert threshold. This repository builds the twin
layer by layer (observations -> representation -> learning -> prediction ->
interpretation -> decision), one layer per checkpoint.

## Repository layout

```
configs/    basins.yaml - basins, inputs, paths (the only file you edit)
            cp2.yaml - CP2 protocol, features, baselines, metrics
            cp3.yaml - CP3 LSTM v1, LSTM folds, matched RF, extra metrics
            cp4.yaml - CP4 hold-out, zone basin, ablation variants, pivot criteria
src/data/   CP1 observation layer: readers, selection, ingestion, figures
src/features/    CP2 samples, targets, representations A and B
src/evaluation/  CP2 folds + hold-out guard, metrics + bootstrap, figures
src/baselines/   CP2 persistence, climatology, Random Forest, entry point run_cp2
src/learning/    CP3 NH export (representation C), LSTM folds, LSTM runs, evaluation
src/prediction/  CP4 source ablation, hold-out / zone export, hold-out LSTM runs, evaluation
                 (pivot check: src/evaluation/pivot_check.py)
tests/      smoke_test.py - runs the whole pipeline on fake data
            test_cp2.py - leakage and protocol tests (pytest)
            test_cp3.py - CP3 alignment, LSTM folds, agreement with NeuralHydrology
            test_cp4.py - ablation columns, causality of the variants, hold-out fold, pivot rules
notebooks/  exploration only (nothing the results depend on)
results/    tables and figures per checkpoint (results/cp1/ ...)
paper/      article sources
data/       NOT in git: processed tables are regenerated from LamaH-CE
```

## CP1 - how to run (CPU, a few minutes)

1. Open this folder in VS Code and create an environment (terminal in VS Code):

   Windows (PowerShell):
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   macOS / Linux:
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Check the environment on fake data (no LamaH needed):
   ```
   python -m tests.smoke_test
   ```
   The last line must be `SMOKE TEST OK`.

3. Point the config at your data: in `configs/basins.yaml` set `lamah_root` to the
   folder that contains `A_basins_total_upstrm`, `D_gauges`, ... (forward slashes).

4. Check that every needed file exists and see the real column names:
   ```
   python -m src.data.inspect_files --config configs/basins.yaml
   ```

5. (Optional) Reproduce the basin selection:
   ```
   python -m src.data.select_basins --config configs/basins.yaml
   ```
   -> `results/cp1/basin_candidates.csv`

6. Build the observation layer:
   ```
   python -m src.data.build_dataset --config configs/basins.yaml
   ```
   -> `data/processed/basin_<id>.csv` (aligned daily table per basin)
   -> `results/cp1/basin_summary.csv`, `gap_report.csv`, `events_Q99.csv`
   -> `results/cp1/fig_cp1_record_overview.png/.pdf`, `fig_cp1_regimes.png/.pdf`

## CP2 - how to run (CPU, ~10 min on an M1)

CP2 adds the representation layer, the baselines and the evaluation protocol. Every
decision (lead time, folds, purge, thresholds, features, RF hyperparameters, bootstrap)
is in `configs/cp2.yaml`; the code reads it and hard-codes none of it.

1. Install the new dependencies (`scikit-learn`, `pytest`):
   ```
   pip install -r requirements.txt
   ```
2. Check the environment and the protocol on fake / synthetic data:
   ```
   python -m tests.smoke_test      # CP1 + CP2 end-to-end, last line: SMOKE TEST OK
   pytest -q                       # leakage and protocol tests (tests/test_cp2.py)
   ```
3. Run the baselines on the processed tables of CP1 (`data/processed/basin_<id>.csv`):
   ```
   python -m src.baselines.run_cp2 --config configs/cp2.yaml
   ```
   -> `results/cp2/table_cp2_main.csv/.md`, `SUMMARY.md`, `folds.csv`,
      `metrics_by_fold.csv`, `metrics_pooled.csv`, `predictions.csv.gz`, `run_info.json`,
      `fig_cp2_protocol.png/.pdf`, `fig_cp2_skill.png/.pdf`, `isel_qceq_days.csv`
4. (Robustness check) RF on pure leave-one-year-out folds, representation A, seed 0:
   ```
   python -m src.baselines.run_cp2 --config configs/cp2.yaml --folds loyo
   ```
   -> `results/cp2/table_cp2_loyo.csv`, `folds_loyo.csv` (SUMMARY.md is refreshed)

`--quick` (1 seed, representation A only) writes to `results/cp2/quick/` for debugging.

Protocol in short: one sample per issue date t, target = q_target(t+2), assigned to the
hydrological year (Oct-Sep) of the target. Development HY1982-2010 -> 6 blocked
leave-years-out folds with a 32-day purge around each test block; hold-out HY2011-2017
is never loaded at CP2 (a guard raises unless `allow_holdout=True`, reserved for CP4).
Thresholds (Q95, Q99), climatology and RF are fitted on each fold's training targets only.
Metrics are computed once on the pooled test predictions of all folds, with 90 %
intervals from a bootstrap over whole hydrological years.

## CP3 - how to run (CPU, ~3.7 h of LSTM training on an M1, in sessions)

CP3 trains one LSTM (NeuralHydrology `cudalstm`, fixed a priori, no tuning) on all three
basins and compares it with persistence, climatology and RF on the same folds, training
days and test days. Every decision is in `configs/cp3.yaml` (the rest comes from cp2.yaml).

1. Install the new dependencies (`neuralhydrology`, `torch` CPU, `xarray`, `netCDF4`):
   ```
   pip install -r requirements.txt
   ```
2. Checks: `python -m tests.smoke_test` (now CP1 + CP2 + CP3) and `pytest -q`.
3. Export representation C (NetCDF per basin + static attributes, outside git):
   ```
   python -m src.learning.export_nh --config configs/cp3.yaml     # -> data/nh/
   ```
4. Commit the code first (`run_info` must show `git_dirty: false`), then train. Runs
   (6 folds x 3 seeds, ~12-13 min each with 4 torch threads) are resumable: run them in
   sessions, on the charger, e.g. one seed (6 runs, ~75 min) per session:
   ```
   python -m src.learning.run_lstm --config configs/cp3.yaml --probe   # optional timing probe, 2 epochs
   caffeinate -i python -m src.learning.run_lstm --config configs/cp3.yaml --max-runs 6
   python -m src.learning.run_lstm --config configs/cp3.yaml --status  # done / missing runs
   ```
   NH run folders, generated NH configs and raw predictions go to `data/nh_runs/` (not in git).
5. Evaluate (matched RF + baselines, metrics, paired bootstrap; a few minutes):
   ```
   python -m src.learning.evaluate_cp3 --config configs/cp3.yaml
   ```
   -> `results/cp3/results_v1_H7.csv`, `table_main.md`, `folds_cp3.csv`, `metrics_by_fold.csv`,
      `run_info.json`, `preds/lstm_f<k>_s<seed>.csv`, `fig_delta.png/.pdf`

LSTM folds: same 6 blocks as CP2; training targets before a block keep the CP2 32-day
purge; training issue dates after a block start 367 days (seq_length + 2) after it, so no
365-day input window contains a test-block day. RF, climatology and the thresholds are
re-fitted on exactly the LSTM training days of each fold; all models are scored on the
CP2 test days that have an LSTM prediction (the first block loses the days without 365
days of history). CP2 numbers in `results/cp2/` are unchanged.

## CP4 - how to run (CPU: ~15 min RF ablation + ~50 min hold-out LSTM on an M1)

CP4 tests the twin on unseen cases and ablates its input sources. Every decision (hold-out,
zone basin 569, the exact feature columns of each ablation variant, the pre-registered pivot
criteria) is in `configs/cp4.yaml`; the rest comes from cp3.yaml / cp2.yaml.

1. Checks: `python -m tests.smoke_test` (CP1 + CP2 + CP3 + CP4) and `pytest -q`.
2. **Commit the code and `configs/cp4.yaml` before any real run.** The hold-out
   (HY2011-2017) is evaluated once with this frozen configuration. CP4 `git_dirty` is computed
   on `src/`, `tests/`, `configs/`, `requirements.txt` only.
3. Source ablation (RF-A, development folds, matched CP3 protocol; `full` must reproduce
   the CP3 RF numbers, asserted):
   ```
   python -m src.prediction.ablation --config configs/cp4.yaml
   ```
4. Zone basin table (CP1 code) + NH export with the hold-out targets (outside git):
   ```
   python -m src.prediction.export_holdout --config configs/cp4.yaml   # -> data/nh_holdout/
   ```
5. Hold-out LSTM v1 (CP3 configuration, trained on HY1982-2010, 3 seeds, resumable):
   ```
   caffeinate -i python -m src.prediction.run_holdout_lstm --config configs/cp4.yaml --max-runs 1  # timing
   caffeinate -i python -m src.prediction.run_holdout_lstm --config configs/cp4.yaml
   python -m src.prediction.run_holdout_lstm --config configs/cp4.yaml --status
   ```
6. Evaluate hold-out, unseen zone (569) and unseen event, then the pivot check:
   ```
   python -m src.prediction.evaluate_holdout --config configs/cp4.yaml
   python -m src.evaluation.pivot_check --config configs/cp4.yaml
   ```
   -> `results/cp4/ablation_H7.csv`, `holdout_H7.csv`, `table_ablation.md`, `table_holdout.md`,
      `table_events.md`, `fig_ablation`, `fig_events`, `pivot_check.md`, `run_info.json`

## Design decisions fixed at CP1

* **Issue time:** end of day t (24:00 UTC). LamaH daily values aggregate
  00:00-23:59 UTC, so the day-t mean of every gauge and forcing is known at issue time.
* **Target:** mean discharge of day t+2 at the outlet gauge (m3/s).
* **Inputs:** only data up to day t. ERA5-Land is a reanalysis (observations), not a
  forecast, so using it for t+1/t+2 is a "perfect forecast" upper bound, reported
  separately in the CP4 ablation - never in the main results.
* **Gaps:** -999 -> NaN on an explicit daily calendar; no extra interpolation here.
* **Threshold:** Q99 in the CP1 tables is descriptive (full record). The alert
  threshold used for modelling is computed on training years only (CP2).

## Data and licence

LamaH-CE daily (Klingler et al., 2021, ESSD 13, 4529-4565,
https://doi.org/10.5194/essd-13-4529-2021; data https://doi.org/10.5281/zenodo.4525244),
CC BY 4.0. Runoff data providers that must be cited when using LamaH-CE:
BAFU, CHMI, GKD, HZB, LUBW (see the dataset's Info/References file).
# Basin-flow-rates-LamaH-CE
