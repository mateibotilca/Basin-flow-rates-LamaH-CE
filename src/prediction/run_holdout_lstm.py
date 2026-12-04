"""CP4 Step 4: LSTM v1 trained on HY1982-2010, tested once on HY2011-2017 (+ the zone basin).

Exactly the CP3 LSTM v1 (configs/cp3.yaml `lstm`: 30 epochs, no validation period), one model
on the 3 training basins per seed. NH training period = issue dates from the first date with
365 days of history to the last development target - lead (targets <= 2010-09-30); NH test
period = hold-out issue dates; test basins = training basins + zone basin (unseen in training).

Resumable like CP3: a finished run leaves `<runs_dir>/preds/lstm_holdout_s<seed>.csv` and
`<runs_dir>/info/lstm_holdout_s<seed>.json` (written last = done marker).
Checks per run: NH training sample count = expected (src.learning.run_lstm); the attribute
scaler of the run equals the mean / std of the training basins only (the zone basin does not
enter it); predictions exist for every test basin. A run longer than
`holdout.max_minutes_per_run` stops the session (stop and ask).

Usage:
    python -m src.prediction.run_holdout_lstm --config configs/cp4.yaml --max-runs 1   # seed 0 first: timing
    caffeinate -i python -m src.prediction.run_holdout_lstm --config configs/cp4.yaml
    python -m src.prediction.run_holdout_lstm --config configs/cp4.yaml --status
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.learning.export_nh import load_nh_frame
from src.learning.run_lstm import nh_version, train_and_test
from src.prediction.common import git_info_code, holdout_fold, load_cp4
from src.prediction.export_holdout import TEST_BASIN_FILE, basin_lists


def holdout_cfg3(cfg4: dict, cfg3: dict) -> dict:
    """CP3 config pointed at the hold-out export / run folder; LSTM block unchanged."""
    c = copy.deepcopy(cfg3)
    c["nh_data"]["data_dir"] = cfg4["holdout"]["nh_data_dir"]
    c["nh_data"]["test_basin_file"] = TEST_BASIN_FILE
    c["lstm"]["runs_dir"] = cfg4["holdout"]["runs_dir"]
    c["lstm"]["seeds"] = list(cfg4["holdout"]["seeds"])
    return c


def run_name(seed: int) -> str:
    return f"lstm_holdout_s{seed}"


def make_fold(cfg2, cfg3h, bcfg):
    first = min(load_nh_frame(cfg3h, b["id"]).index.min() for b in bcfg["basins"])
    fold = holdout_fold(cfg2, cfg3h, first)
    lead = int(cfg2["lead_days"])
    last_train_target = max(e for _, e in fold.train_periods) + pd.Timedelta(days=lead)
    if last_train_target >= fold.first_day:
        raise AssertionError(f"a training target ({last_train_target.date()}) falls in the hold-out")
    return fold


def check_attribute_scaler(run_dir: Path, cfg3h: dict, train_ids: list[int]) -> dict:
    """The run's attribute scaler must come from the training basins only."""
    sc = yaml.safe_load((run_dir / "train_data" / "train_data_scaler.yml").read_text(encoding="utf-8"))
    a = pd.read_csv(Path(cfg3h["nh_data"]["data_dir"]) / "attributes" / "attributes.csv", index_col=0)
    a.index = a.index.astype(str)
    tr = a.loc[[str(i) for i in train_ids], cfg3h["nh_data"]["static_attributes"]]
    for k, ref in (("attribute_means", tr.mean()), ("attribute_stds", tr.std())):
        got = pd.Series(sc[k]).reindex(ref.index).astype(float)
        if not np.allclose(got.to_numpy(), ref.to_numpy(), rtol=1e-9):
            raise AssertionError(f"{run_dir}: NH {k} is not computed from the training basins only:\n{got}\n{ref}")
    return {"attribute_scaler_from_training_basins_only": True}


def status(cfg3h) -> list[tuple[int, bool]]:
    rd = Path(cfg3h["lstm"]["runs_dir"])
    return [(s, (rd / "info" / f"{run_name(s)}.json").exists()) for s in cfg3h["lstm"]["seeds"]]


def main() -> None:
    ap = argparse.ArgumentParser(description="CP4: hold-out LSTM v1 runs (NeuralHydrology)")
    ap.add_argument("--config", default="configs/cp4.yaml")
    ap.add_argument("--threads", type=int, default=None, help="torch threads (default: cp3 lstm.torch_threads)")
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many runs")
    ap.add_argument("--status", action="store_true", help="list finished / missing runs and exit")
    ap.add_argument("--allow-dirty", action="store_true", help="run with uncommitted code (recorded as dirty)")
    args = ap.parse_args()
    logging.getLogger("neuralhydrology").setLevel(logging.INFO)

    cfg4, cfg3, cfg2, bcfg = load_cp4(args.config)
    cfg3h = holdout_cfg3(cfg4, cfg3)
    rd = Path(cfg3h["lstm"]["runs_dir"])
    threads = args.threads or int(cfg3h["lstm"]["torch_threads"])
    limit = float(cfg4["holdout"]["max_minutes_per_run"])
    if args.status:
        st = status(cfg3h)
        for s, done in st:
            print(f"  {run_name(s)}: {'done' if done else 'missing'}")
        print(f"{sum(d for _, d in st)}/{len(st)} runs done")
        return

    fold = make_fold(cfg2, cfg3h, bcfg)
    train_ids, test_ids = basin_lists(bcfg, cfg4)
    print(f"Hold-out LSTM: train issue dates {[(str(a.date()), str(b.date())) for a, b in fold.train_periods]}, "
          f"test issue dates {fold.test_period[0].date()} .. {fold.test_period[1].date()}, "
          f"train basins {train_ids}, test basins {test_ids}")
    (rd / "preds").mkdir(parents=True, exist_ok=True)
    (rd / "info").mkdir(parents=True, exist_ok=True)
    todo = [s for s, done in status(cfg3h) if not done]
    git = git_info_code(cfg4["git_code_paths"])
    if git["git_dirty"] and todo and not args.allow_dirty:
        raise SystemExit(f"Uncommitted code changes {git['git_dirty_code_paths']}: commit before the hold-out "
                         "runs, or pass --allow-dirty (recorded as dirty).")
    print(f"{len(todo)} runs to do (threads {threads}, stop if a run takes > {limit:.0f} min)")
    t_start, n_done = time.perf_counter(), 0
    for seed in todo:
        if args.max_runs is not None and n_done >= args.max_runs:
            break
        name = run_name(seed)
        git = git_info_code(cfg4["git_code_paths"])
        print(f"[{name}] start {datetime.now():%H:%M:%S} (git {str(git['git_commit'])[:7]}, dirty {git['git_dirty']})")
        r = train_and_test(cfg3h, bcfg, fold, seed, rd / name, threads)
        preds = r.pop("_preds")
        missing = sorted(set(map(str, test_ids)) - set(preds["basin"].astype(str)))
        if missing:
            raise AssertionError(f"{name}: no test predictions for basins {missing}")
        checks = check_attribute_scaler(Path(r["run_dir"]), cfg3h, train_ids)
        preds.to_csv(rd / "preds" / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        info = {"run": name, "seed": seed, **git, "neuralhydrology": nh_version(),
                "finished": datetime.now().isoformat(timespec="seconds"), **checks,
                "train_basins": train_ids, "test_basins": test_ids, **r}
        (rd / "info" / f"{name}.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        n_done += 1
        minutes = r["seconds"]["total"] / 60
        print(f"[{name}] done in {minutes:.1f} min ({r['seconds']['per_epoch']} s/epoch)")
        if minutes > limit:
            raise SystemExit(f"STOP: {minutes:.1f} min > {limit:.0f} min per run. Ask before continuing "
                             "(fallback in the brief: 1 seed, labelled as such).")
    left = sum(not d for _, d in status(cfg3h))
    print(f"Session: {n_done} runs in {(time.perf_counter() - t_start) / 60:.1f} min; {left} runs left.")


if __name__ == "__main__":
    main()
