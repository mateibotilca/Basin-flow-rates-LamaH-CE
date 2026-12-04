"""CP3: train and test LSTM v1 (NeuralHydrology cudalstm) on the 6 blocked folds x seeds.

One model on all basins per (fold, seed). Runs are resumable: a finished run leaves
`<runs_dir>/preds/lstm_f<k>_s<seed>.csv` and `<runs_dir>/info/lstm_f<k>_s<seed>.json`
(the info file is written last and is the "done" marker); an interrupted run is restarted
from scratch. Everything is written under `lstm.runs_dir` (outside git), so the git state
stays clean during the runs; `src.learning.evaluate_cp3` copies the predictions into
results/cp3/preds/.

Before training, the number of NH training samples is compared with the expected count from
`src.learning.common.lstm_train_issue_dates`; a mismatch stops the run.

Usage:
    # timing probe (fold 0, seed 0, 2 epochs; nothing is marked as done)
    python -m src.learning.run_lstm --config configs/cp3.yaml --probe [--epochs 2] [--threads 4]
    # real runs (seed-major order); stop after N runs or when the next one would not fit
    caffeinate -i python -m src.learning.run_lstm --config configs/cp3.yaml [--max-runs 6] [--max-minutes 90]
    python -m src.learning.run_lstm --config configs/cp3.yaml --status
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines.run_cp2 import git_info
from src.learning.common import fmt_date, load_cp3, lstm_folds, lstm_train_issue_dates
from src.learning.export_nh import load_nh_frame

NH_KEYS = ["model", "head", "output_activation", "seq_length", "predict_last_n", "hidden_size",
           "output_dropout", "optimizer", "learning_rate", "batch_size", "epochs", "loss",
           "clip_gradient_norm", "device", "num_workers"]


def run_name(fold: int, seed: int) -> str:
    return f"lstm_f{fold}_s{seed}"


def nh_config(cfg3: dict, fold, seed: int, run_parent: Path, epochs: int | None = None) -> dict:
    nd, lc = cfg3["nh_data"], cfg3["lstm"]
    data_dir = Path(nd["data_dir"])
    c = {k: lc[k] for k in NH_KEYS}
    if epochs is not None:
        c["epochs"] = int(epochs)
    c.update({
        "experiment_name": run_name(fold.fold_id, seed),
        "run_dir": str(run_parent),
        "dataset": "generic",
        "data_dir": str(data_dir),
        "train_basin_file": str(data_dir / "basins.txt"),
        "validation_basin_file": str(data_dir / "basins.txt"),   # unused: validate_every is not set
        # CP4: the test basins may include basins never seen in training (unseen zone)
        "test_basin_file": str(data_dir / nd.get("test_basin_file", "basins.txt")),
        "train_start_date": [fmt_date(s) for s, _ in fold.train_periods],
        "train_end_date": [fmt_date(e) for _, e in fold.train_periods],
        "test_start_date": fmt_date(fold.test_period[0]),
        "test_end_date": fmt_date(fold.test_period[1]),
        "dynamic_inputs": list(nd["dynamic_inputs"]),
        "static_attributes": list(nd["static_attributes"]),
        "target_variables": [nd["target"]],
        "seed": int(seed),
        "metrics": ["NSE"],
        "save_weights_every": int(c["epochs"]),
        "log_interval": 5,
        "log_tensorboard": False,
        "verbose": 0,
    })
    return c


def expected_train_samples(cfg3: dict, bcfg: dict, fold) -> dict[str, int]:
    out = {}
    for b in bcfg["basins"]:
        out[str(b["id"])] = len(lstm_train_issue_dates(load_nh_frame(cfg3, b["id"]), fold, cfg3))
    return out


def read_test_predictions(run_dir: Path, target: str) -> pd.DataFrame:
    files = sorted(run_dir.glob("test/model_epoch*/test_results.p"))
    if len(files) != 1:
        raise FileNotFoundError(f"{run_dir}: expected one test_results.p, found {files}")
    with open(files[0], "rb") as fp:
        res = pickle.load(fp)
    rows = []
    for basin, freqs in res.items():
        x = freqs["1D"]["xr"]
        obs = x[f"{target}_obs"].isel(time_step=-1).to_series()
        sim = x[f"{target}_sim"].isel(time_step=-1).to_series()
        rows.append(pd.DataFrame({"basin": basin, "date": obs.index, "q_obs_t2": obs.to_numpy(),
                                  "q_pred": sim.reindex(obs.index).to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def train_and_test(cfg3, bcfg, fold, seed, run_parent: Path, threads: int, epochs=None) -> dict:
    import torch
    from neuralhydrology.evaluation import get_tester
    from neuralhydrology.training.basetrainer import BaseTrainer
    from neuralhydrology.utils.config import Config

    torch.set_num_threads(int(threads))
    if run_parent.exists():
        shutil.rmtree(run_parent)              # leftovers of an interrupted run
    run_parent.mkdir(parents=True)
    c = nh_config(cfg3, fold, seed, run_parent, epochs)
    cfg_file = run_parent / "nh_config.yml"
    with open(cfg_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(c, f, sort_keys=False)

    expected = expected_train_samples(cfg3, bcfg, fold)
    t0 = time.perf_counter()
    trainer = BaseTrainer(cfg=Config(cfg_file))
    trainer.initialize_training()
    n_nh = len(trainer.loader.dataset)
    t_init = time.perf_counter() - t0
    if n_nh != sum(expected.values()):
        raise RuntimeError(f"NH has {n_nh} training samples, expected {sum(expected.values())} {expected}: "
                           "the fold periods are not what NH uses - stopping before training")
    t0 = time.perf_counter()
    trainer.train_and_validate()
    t_train = time.perf_counter() - t0
    run_dir = Path(trainer.cfg.run_dir)

    t0 = time.perf_counter()
    cfg_run = Config(run_dir / "config.yml")
    tester = get_tester(cfg=cfg_run, run_dir=run_dir, period="test", init_model=True)
    tester.evaluate(save_results=True, metrics=cfg_run.metrics)
    preds = read_test_predictions(run_dir, cfg3["nh_data"]["target"])
    t_test = time.perf_counter() - t0
    return {"run_dir": str(run_dir), "n_train_samples": n_nh, "n_train_samples_per_basin": expected,
            "epochs": c["epochs"], "threads": int(threads), "torch_version": torch.__version__,
            "seconds": {"init": round(t_init, 1), "train": round(t_train, 1), "test": round(t_test, 1),
                        "per_epoch": round(t_train / c["epochs"], 2),
                        "total": round(t_init + t_train + t_test, 1)},
            "train_periods": [[str(s.date()), str(e.date())] for s, e in fold.train_periods],
            "test_period": [str(fold.test_period[0].date()), str(fold.test_period[1].date())],
            "_preds": preds}


def nh_version() -> str:
    from importlib.metadata import version
    return version("neuralhydrology")


def status(cfg3, folds) -> list[tuple[int, int, bool]]:
    rd = Path(cfg3["lstm"]["runs_dir"])
    return [(f.fold_id, s, (rd / "info" / f"{run_name(f.fold_id, s)}.json").exists())
            for s in cfg3["lstm"]["seeds"] for f in folds]


def main() -> None:
    ap = argparse.ArgumentParser(description="CP3: LSTM v1 runs (NeuralHydrology)")
    ap.add_argument("--config", default="configs/cp3.yaml")
    ap.add_argument("--probe", action="store_true", help="timing probe: one run, few epochs, not marked done")
    ap.add_argument("--epochs", type=int, default=None, help="probe only (default 2)")
    ap.add_argument("--fold", type=int, default=0, help="probe only")
    ap.add_argument("--seed", type=int, default=None, help="probe only (default: first seed)")
    ap.add_argument("--threads", type=int, default=None, help="torch threads (default: lstm.torch_threads)")
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many runs")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="do not start a run that would end after this many minutes")
    ap.add_argument("--status", action="store_true", help="list finished / missing runs and exit")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run even with uncommitted changes (real runs must come from committed code)")
    args = ap.parse_args()
    logging.getLogger("neuralhydrology").setLevel(logging.INFO)

    cfg3, cfg2, bcfg = load_cp3(args.config)
    lc = cfg3["lstm"]
    rd = Path(lc["runs_dir"])
    first = min(load_nh_frame(cfg3, b["id"]).index.min() for b in bcfg["basins"])
    folds = lstm_folds(cfg2, cfg3, first)
    threads = args.threads or int(lc["torch_threads"])
    budget = float(lc["budget_minutes_per_run"])

    if args.status:
        st = status(cfg3, folds)
        for k, s, done in st:
            print(f"  {run_name(k, s)}: {'done' if done else 'missing'}")
        print(f"{sum(d for *_, d in st)}/{len(st)} runs done")
        return

    if args.probe:
        seed = lc["seeds"][0] if args.seed is None else args.seed
        epochs = args.epochs or 2
        fold = folds[args.fold]
        parent = rd / "probe" / f"{run_name(fold.fold_id, seed)}_t{threads}_{datetime.now():%m%d_%H%M%S}"
        print(f"Timing probe: fold {fold.fold_id} seed {seed}, {epochs} epochs, {threads} torch threads")
        r = train_and_test(cfg3, bcfg, fold, seed, parent, threads, epochs)
        s = r["seconds"]
        per_run = s["init"] + s["per_epoch"] * lc["epochs"] + s["test"]
        n_runs = len(folds) * len(lc["seeds"])
        print(f"  NH training samples: {r['n_train_samples']} {r['n_train_samples_per_basin']}")
        print(f"  init {s['init']} s | {s['per_epoch']} s/epoch | test {s['test']} s")
        print(f"  extrapolated: {per_run / 60:.1f} min per run with {lc['epochs']} epochs, "
              f"{n_runs * per_run / 3600:.2f} h for {n_runs} runs (budget {budget:.0f} min/run)")
        print(f"  probe predictions: {r['_preds']['q_pred'].notna().sum()} finite of {len(r['_preds'])}")
        return

    (rd / "preds").mkdir(parents=True, exist_ok=True)
    (rd / "info").mkdir(parents=True, exist_ok=True)
    todo = [(k, s) for k, s, done in status(cfg3, folds) if not done]
    git = git_info()
    if git["git_dirty"] and todo and not args.allow_dirty:
        raise SystemExit("Uncommitted changes (`git status --porcelain` is not empty): commit the code before "
                         "the real runs, or pass --allow-dirty (the runs will be recorded as dirty).")
    print(f"{len(todo)} runs to do (threads {threads}, budget {budget:.0f} min/run)")
    t_start, last, n_done = time.perf_counter(), None, 0
    for k, seed in todo:
        if args.max_runs is not None and n_done >= args.max_runs:
            break
        if args.max_minutes is not None and last is not None:
            if (time.perf_counter() - t_start + last) / 60 > args.max_minutes:
                print(f"  next run would exceed --max-minutes {args.max_minutes:g}; stopping")
                break
        name = run_name(k, seed)
        git = git_info()
        print(f"[{name}] start {datetime.now():%H:%M:%S} (git {str(git['git_commit'])[:7]}, dirty {git['git_dirty']})")
        r = train_and_test(cfg3, bcfg, folds[k], seed, rd / name, threads)
        preds = r.pop("_preds")
        preds.to_csv(rd / "preds" / f"{name}.csv", index=False, date_format="%Y-%m-%d")
        info = {"run": name, "fold": k, "seed": seed, **git, "neuralhydrology": nh_version(),
                "finished": datetime.now().isoformat(timespec="seconds"), **r}
        (rd / "info" / f"{name}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        last = r["seconds"]["total"]
        n_done += 1
        flag = "  OVER BUDGET" if last / 60 > budget else ""
        print(f"[{name}] done in {last / 60:.1f} min ({r['seconds']['per_epoch']} s/epoch){flag}")
    left = sum(not d for *_, d in status(cfg3, folds))
    print(f"Session: {n_done} runs in {(time.perf_counter() - t_start) / 60:.1f} min; {left} runs left.")


if __name__ == "__main__":
    main()
