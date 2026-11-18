"""CP3 evaluation: matched baselines + RF, LSTM predictions, metrics, paired bootstrap, outputs.

For every basin and fold:
    training days = the LSTM training target days of the fold (src.learning.common); the
                    alert thresholds, climatology and RF-A (CP2 hyper-parameters, seeds of
                    `matched_rf.seeds`) are fitted on exactly these days
    test days     = CP2 test days of the fold where every LSTM seed has a finite prediction
                    (first block: no prediction without 365 days of history) - all models are
                    scored on this same set
LSTM predictions < 0 are counted, then clipped to 0. Metrics and the hydrological-year
bootstrap are the CP2 code (src.evaluation.metrics, src.baselines.run_cp2.evaluate): pooled over
folds; point = mean over seeds; interval = percentiles of the draws pooled over seeds;
seed_min / seed_max = range of the per-seed pooled metric. Delta (LSTM - RF) uses the same
bootstrap resamples for both models (paired): per draw, seed-mean LSTM minus seed-mean RF.

Outputs (results_dir): results_v1_H7.csv, table_main.md, folds_cp3.csv, run_info.json,
preds/lstm_f<k>_s<seed>.csv (copied from the run folder), fig_delta.png/.pdf

Usage:
    python -m src.learning.evaluate_cp3 --config configs/cp3.yaml
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.models import Climatology, fit_predict_rf, fold_thresholds, persistence_predict
from src.baselines.run_cp2 import evaluate, git_info, package_versions
from src.evaluation import metrics as M
from src.evaluation.folds import make_folds
from src.features.build_features import build_samples, load_basin_table
from src.learning.common import load_cp3, lstm_folds, lstm_train_issue_dates
from src.learning.export_nh import load_nh_frame
from src.learning.run_lstm import nh_version, run_name

MODELS = ["persistence", "climatology", "rf", "lstm"]
LABELS = {"persistence": "Persistence", "climatology": "Climatology", "rf": "RF-A (matched)",
          "lstm": "LSTM v1", "lstm_minus_rf": "Δ LSTM − RF"}
NO_REP, NO_SEED = "none", -1
STOCHASTIC = {"rf", "lstm"}


# ----------------------------------------------------------------------------- inputs
def load_lstm_predictions(cfg3: dict, n_folds: int, lead: int) -> pd.DataFrame:
    rd = Path(cfg3["lstm"]["runs_dir"])
    seeds = cfg3["lstm"]["seeds"]
    missing = [run_name(k, s) for s in seeds for k in range(n_folds)
               if not (rd / "info" / f"{run_name(k, s)}.json").exists()]
    if missing:
        raise SystemExit(f"LSTM runs missing ({len(missing)}): {', '.join(missing)}. "
                         "Run `python -m src.learning.run_lstm --config ...` first.")
    out = []
    for s in seeds:
        for k in range(n_folds):
            p = pd.read_csv(rd / "preds" / f"{run_name(k, s)}.csv", parse_dates=["date"])
            p["fold"], p["seed"] = k, s
            out.append(p)
    p = pd.concat(out, ignore_index=True)
    p["basin_id"] = p["basin"].astype(int)
    p["target_date"] = p["date"] + pd.Timedelta(days=lead)
    return p


# ----------------------------------------------------------------------------- predictions
def run_basin(b: dict, cfg2: dict, cfg3: dict, bcfg: dict, lstm: pd.DataFrame, folds_l, stats: dict):
    rep = cfg3["matched_rf"]["representation"]
    rf_cfg = cfg2["baselines"]["random_forest"]
    clim_w = cfg2["baselines"]["climatology"]["smooth_window_days"]
    quantiles = cfg2["threshold_quantiles"]
    seeds_l, seeds_rf = cfg3["lstm"]["seeds"], cfg3["matched_rf"]["seeds"]
    clip = bool(cfg3["evaluation"]["clip_negative_predictions"])
    bid = b["id"]

    s = build_samples(load_basin_table(cfg2["processed_dir"], bid), cfg2, bcfg["meteo_vars"],
                      basin_id=bid, representations=[rep])
    meta, X = s.meta, s.X[rep].to_numpy()
    y = meta["y"].to_numpy()
    nh = load_nh_frame(cfg3, bid)
    folds2 = make_folds(meta, cfg2, "blocked")
    lb = lstm[lstm.basin_id == bid]
    preds, fold_rows = [], []
    n_neg = {sd: 0 for sd in seeds_l}
    n_dropped = 0
    for f2, fl in zip(folds2, folds_l):
        k = f2.fold_id
        tr_dates = lstm_train_issue_dates(nh, fl, cfg3)
        tr = meta.index.isin(tr_dates)
        if tr.sum() != len(tr_dates):
            raise AssertionError(f"basin {bid} fold {k}: LSTM training days missing from the CP2 samples")
        if (tr & f2.test).any():
            raise AssertionError(f"basin {bid} fold {k}: a training day is a test day")
        P = (lb[lb.fold == k].pivot(index="date", columns="seed", values="q_pred")
             .reindex(index=meta.index[f2.test], columns=seeds_l))
        ok = np.isfinite(P.to_numpy()).all(axis=1)
        te = np.flatnonzero(f2.test)[ok]
        n_dropped += int((~ok).sum())
        obs_nh = (lb[(lb.fold == k) & (lb.seed == seeds_l[0])].set_index("date")["q_obs_t2"]
                  .reindex(meta.index[te]).to_numpy())
        if not np.allclose(obs_nh, y[te], rtol=1e-5, atol=1e-4):
            raise AssertionError(f"basin {bid} fold {k}: NH observed q_t2 differs from q_target(t+2)")

        thr = fold_thresholds(y[tr], quantiles)
        fold_rows.append({"basin_id": bid, "fold": k, "test_hy_first": fl.test_hy[0], "test_hy_last": fl.test_hy[1],
                          "n_train_cp2": int(f2.train.sum()), "n_train_cp3": int(tr.sum()),
                          "n_test_cp2": int(f2.test.sum()), "n_test_cp3": len(te),
                          "n_test_dropped": int((~ok).sum()),
                          "lstm_train_periods": "; ".join(f"{a.date()}..{e.date()}" for a, e in fl.train_periods),
                          **{f"thr_{q}": v for q, v in thr.items()}})
        base = pd.DataFrame({"basin_id": bid, "fold": k, "issue_date": meta.index[te],
                             "target_date": meta["target_date"].to_numpy()[te],
                             "target_hy": meta["target_hy"].to_numpy()[te], "y_obs": y[te],
                             **{f"thr_{q}": thr[q] for q in quantiles}})

        def emit(model, r, seed, p):
            d = base.copy()
            d.insert(1, "model", model)
            d.insert(2, "representation", r)
            d.insert(3, "seed", seed)
            d["y_pred"] = p
            preds.append(d)

        emit("persistence", NO_REP, NO_SEED, persistence_predict(meta["q_issue"].to_numpy()[te]))
        clim = Climatology(clim_w).fit(meta["target_date"].to_numpy()[tr], y[tr])
        emit("climatology", NO_REP, NO_SEED, clim.predict(meta["target_date"].to_numpy()[te]))
        t0 = time.perf_counter()
        for sd in seeds_rf:
            emit("rf", rep, sd, fit_predict_rf(rf_cfg, sd, X[tr], y[tr], X[te]))
        stats["rf_seconds"] = stats.get("rf_seconds", 0.0) + time.perf_counter() - t0
        for sd in seeds_l:
            p = P[sd].to_numpy()[ok].astype(float)
            n_neg[sd] += int((p < 0).sum())
            emit("lstm", "C_sequence", sd, np.clip(p, 0, None) if clip else p)
    stats.setdefault("lstm_negative_predictions", {})[str(bid)] = {str(k): v for k, v in n_neg.items()}
    stats.setdefault("test_days_dropped", {})[str(bid)] = n_dropped
    stats.setdefault("test_days_evaluated", {})[str(bid)] = int(sum(len(p) for p in preds) / (2 + len(seeds_rf) + len(seeds_l)))
    return preds, fold_rows


# ----------------------------------------------------------------------------- peak bias
def peak_group_stats(g: pd.DataFrame, thr_name: str, dev_hy: list[int]) -> np.ndarray:
    """Per-HY (sum obs, sum pred, n days) over days with obs > the fold's threshold."""
    m = (g["y_obs"] > g[f"thr_{thr_name}"]).to_numpy()
    pos = {h: i for i, h in enumerate(dev_hy)}
    gi = np.array([pos[h] for h in g["target_hy"].to_numpy()[m]], dtype=int)
    out = np.zeros((len(dev_hy), 3))
    out[:, 0] = np.bincount(gi, weights=g["y_obs"].to_numpy()[m], minlength=len(dev_hy))
    out[:, 1] = np.bincount(gi, weights=g["y_pred"].to_numpy()[m], minlength=len(dev_hy))
    out[:, 2] = np.bincount(gi, minlength=len(dev_hy))
    return out


def peak_bias(S: np.ndarray) -> np.ndarray:
    """100 * (sum pred - sum obs) / sum obs from summed statistics (..., 3)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * (S[..., 1] - S[..., 0]) / S[..., 0]


# ----------------------------------------------------------------------------- aggregation
def long_table(pred, pooled, draws, cfg2, cfg3, bcfg) -> pd.DataFrame:
    thr_names = list(cfg2["threshold_quantiles"])
    ci = cfg2["metrics"]["bootstrap"]["ci"]
    bs = cfg2["metrics"]["bootstrap"]
    dev_hy = list(range(cfg2["development_hy"][0], cfg2["development_hy"][1] + 1))
    W = M.bootstrap_weights(len(dev_hy), int(bs["n_resamples"]), int(bs["seed"]))  # same W as evaluate()
    pk = cfg3["evaluation"]["peak_bias_threshold"]
    pk_name = f"peak_bias_{pk}"
    names = M.metric_names(thr_names)
    info = {b["id"]: b for b in bcfg["basins"]}
    tdef = cfg3["evaluation"]["threshold_def"]

    # peak bias: point per seed + draws, added to pooled / draws
    pooled = pooled.copy()
    pooled[pk_name] = np.nan
    pooled[f"n_exceed_days_{pk}_peak"] = np.nan
    for key, g in pred.groupby(["basin_id", "model", "representation", "seed"], sort=False):
        G = peak_group_stats(g, pk, dev_hy)
        sel = (pooled.basin_id == key[0]) & (pooled.model == key[1]) & (pooled.seed == key[3])
        pooled.loc[sel, pk_name] = float(peak_bias(G.sum(0)))
        draws[key][pk_name] = peak_bias(W @ G)
    names_all = names + [pk_name]

    def n_events(metric, g):
        for t in thr_names:
            if metric.endswith(f"_{t}"):
                return int(g[f"n_exceed_days_{t}"].iloc[0])
        return np.nan

    rows = []
    for (b, model), g in pooled.groupby(["basin_id", "model"], sort=False):
        seeds = list(g["seed"])
        stoch = model in STOCHASTIC
        for m in names_all:
            d = np.concatenate([draws[(b, model, g["representation"].iloc[0], s)][m] for s in seeds])
            lo, hi = M.percentile_interval(d, ci)
            rows.append({"basin_id": b, "model": model, "metric": m, "value": float(g[m].mean()),
                         "ci90_low": lo, "ci90_high": hi,
                         "seed_min": float(g[m].min()) if stoch else np.nan,
                         "seed_max": float(g[m].max()) if stoch else np.nan,
                         "n_seeds": len(seeds) if stoch else 0, "n_days": int(g["n_days"].iloc[0]),
                         "n_events": n_events(m, g)})
    # paired delta
    for b, g in pooled.groupby("basin_id", sort=False):
        gl, gr = g[g.model == "lstm"], g[g.model == "rf"]
        for m in cfg3["evaluation"]["delta_metrics"]:
            dl = np.mean([draws[(b, "lstm", gl.representation.iloc[0], s)][m] for s in gl.seed], axis=0)
            dr = np.mean([draws[(b, "rf", gr.representation.iloc[0], s)][m] for s in gr.seed], axis=0)
            lo, hi = M.percentile_interval(dl - dr, ci)
            rows.append({"basin_id": b, "model": "lstm_minus_rf", "metric": m,
                         "value": float(gl[m].mean() - gr[m].mean()), "ci90_low": lo, "ci90_high": hi,
                         "seed_min": np.nan, "seed_max": np.nan, "n_seeds": len(gl),
                         "n_days": int(gl["n_days"].iloc[0]), "n_events": n_events(m, gl)})
    out = pd.DataFrame(rows)
    out.insert(1, "basin_name", out.basin_id.map(lambda i: info[i]["name"]))
    out.insert(2, "regime", out.basin_id.map(lambda i: info[i]["regime"]))
    out["threshold_def"] = np.where(out.metric.str.contains("_Q"), tdef, "")
    order = {m: i for i, m in enumerate(MODELS + ["lstm_minus_rf"])}
    basin_order = {b["id"]: i for i, b in enumerate(bcfg["basins"])}
    out = out.sort_values(["basin_id", "model"], key=lambda c: c.map(basin_order if c.name == "basin_id" else order),
                          kind="stable")
    return out[["basin_id", "basin_name", "regime", "model", "metric", "value", "ci90_low", "ci90_high",
                "seed_min", "seed_max", "n_seeds", "n_days", "n_events", "threshold_def"]]


# ----------------------------------------------------------------------------- reporting
def _cell(r, nd=2, bold=False, signed=False) -> str:
    if not np.isfinite(r.value):
        return "n/a"
    f = f"{{:{'+' if signed else ''}.{nd}f}}"
    v = f.format(r.value)
    if bold:
        v = f"**{v}**"
    if np.isfinite(r.ci90_low) and np.isfinite(r.ci90_high):
        v += f" [{f.format(r.ci90_low)}, {f.format(r.ci90_high)}]"
    return v


def table_markdown(csv_path: Path, cfg2: dict, cfg3: dict) -> str:
    """Slide-2 table, built only from results_v1_H7.csv."""
    t = pd.read_csv(csv_path)
    metrics = ["NSE", "CSI_Q95", "CSI_Q99"]
    pk = f"peak_bias_{cfg3['evaluation']['peak_bias_threshold']}"
    nb = len(cfg2["folds"]["blocks"])
    ns = len(cfg3["lstm"]["seeds"])
    out = [
        "# CP3 main table - LSTM v1 vs. baselines (development HY"
        f"{cfg2['development_hy'][0]}-{cfg2['development_hy'][1]}, {nb} blocked folds)", "",
        f"Value [90 % HY-bootstrap interval]. RF and LSTM: mean of {ns} seeds; all models scored on the same "
        "days and fitted on the same training days. Best per basin and metric in bold "
        "(ties at 2 decimals all bold). Δ = paired bootstrap of LSTM − RF.", "",
        "| Basin | Model | NSE | CSI@Q95 | CSI@Q99 |", "|---|---|---|---|---|"]
    for b, g in t.groupby("basin_id", sort=False):
        name = g.basin_name.iloc[0]
        models = g[g.model != "lstm_minus_rf"]
        best = {m: models[models.metric == m].value.round(2).max() for m in metrics}
        for model in MODELS:
            cells = []
            for m in metrics:
                r = models[(models.model == model) & (models.metric == m)].iloc[0]
                cells.append(_cell(r, bold=np.isfinite(r.value) and round(r.value, 2) == best[m]))
            out.append(f"| {b} {name} | {LABELS[model]} | " + " | ".join(cells) + " |")
        d = g[g.model == "lstm_minus_rf"].set_index("metric")
        out.append(f"| {b} {name} | {LABELS['lstm_minus_rf']} | "
                   + " | ".join(_cell(d.loc[m], signed=True) for m in metrics) + " |")
    out += ["", "**Seed spread** (min-max of the pooled metric over seeds)", "",
            "| Basin | Model | NSE | CSI@Q95 | CSI@Q99 |", "|---|---|---|---|---|"]
    for b, g in t.groupby("basin_id", sort=False):
        for model in ["rf", "lstm"]:
            gg = g[g.model == model].set_index("metric")
            out.append(f"| {b} | {LABELS[model]} | " + " | ".join(
                f"{gg.at[m, 'seed_min']:.3f}-{gg.at[m, 'seed_max']:.3f}" for m in metrics) + " |")
    out += ["", f"**Peak bias** on days with observed flow above Q99 [%] (negative = peaks under-predicted)", "",
            "| Basin | " + " | ".join(LABELS[m] for m in MODELS) + " | obs. days |",
            "|---|" + "---|" * (len(MODELS) + 1)]
    for b, g in t.groupby("basin_id", sort=False):
        gg = g[g.metric == pk].set_index("model")
        out.append(f"| {b} | " + " | ".join(_cell(gg.loc[m], nd=1, signed=True) for m in MODELS)
                   + f" | {int(gg.loc['lstm', 'n_events'])} |")
    days = t.groupby("basin_id", sort=False).n_days.first()
    out += ["", "Days scored per basin: " + ", ".join(f"{b} {n}" for b, n in days.items()) + ". "
            "Q95 / Q99 = 95th / 99th percentile of daily discharge (exceeded on ~5 % / ~1 % of days), "
            "computed on the training years of each fold. n/a = undefined (no alert issued)."]
    return "\n".join(out) + "\n"


def fig_delta(csv_path: Path, res: Path, cfg3: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = pd.read_csv(csv_path)
    d = t[t.model == "lstm_minus_rf"]
    metrics = cfg3["evaluation"]["delta_metrics"]
    basins = list(dict.fromkeys(d.basin_id))
    colors = ["#0072B2", "#E69F00", "#009E73"]   # Okabe-Ito, colour-blind safe
    fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
    w = 0.25
    for i, m in enumerate(metrics):
        dm = d[d.metric == m].set_index("basin_id").reindex(basins)
        x = np.arange(len(basins)) + (i - 1) * w
        ax.errorbar(x, dm.value, yerr=[dm.value - dm.ci90_low, dm.ci90_high - dm.value], fmt="o", ms=3,
                    capsize=2, lw=1, color=colors[i], label=m.replace("_", "@"))
    ax.axhline(0, color="0.3", lw=0.8)
    names = d.drop_duplicates("basin_id").set_index("basin_id").basin_name
    ax.set_xticks(range(len(basins)), [f"{b}\n{names[b].split(' at ')[0]}" for b in basins], fontsize=7)
    ax.set_ylabel("LSTM − RF (skill units)", fontsize=7)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(res / f"fig_delta.{ext}", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="CP3: evaluation of LSTM v1 vs. matched baselines")
    ap.add_argument("--config", default="configs/cp3.yaml")
    args = ap.parse_args()
    t_start = time.perf_counter()
    git = git_info()                                  # before writing anything
    cfg3, cfg2, bcfg = load_cp3(args.config)
    snapshot = copy.deepcopy(cfg3)
    res = Path(cfg3["results_dir"])
    (res / "preds").mkdir(parents=True, exist_ok=True)
    lead = int(cfg2["lead_days"])
    first = min(load_nh_frame(cfg3, b["id"]).index.min() for b in bcfg["basins"])
    folds_l = lstm_folds(cfg2, cfg3, first)

    print("[1/4] LSTM predictions")
    lstm = load_lstm_predictions(cfg3, len(folds_l), lead)
    print(f"  {len(lstm)} rows from {lstm.groupby(['fold', 'seed']).ngroups} runs")

    print("[2/4] matched baselines and RF")
    stats, preds, fold_rows = {}, [], []
    for b in bcfg["basins"]:
        p, fr = run_basin(b, cfg2, cfg3, bcfg, lstm, folds_l, stats)
        preds += p
        fold_rows += fr
        print(f"  basin {b['id']}: {stats['test_days_evaluated'][str(b['id'])]} test days, "
              f"{stats['test_days_dropped'][str(b['id'])]} dropped (no LSTM prediction), "
              f"LSTM < 0: {stats['lstm_negative_predictions'][str(b['id'])]}")
    pred = pd.concat(preds, ignore_index=True)

    print("[3/4] metrics + paired HY bootstrap")
    pooled, by_fold, draws = evaluate(pred, cfg2)
    tab = long_table(pred, pooled, draws, cfg2, cfg3, bcfg)

    print("[4/4] writing")
    csv = res / "results_v1_H7.csv"
    tab.to_csv(csv, index=False)
    (res / "table_main.md").write_text(table_markdown(csv, cfg2, cfg3), encoding="utf-8")
    pd.DataFrame(fold_rows).to_csv(res / "folds_cp3.csv", index=False, float_format="%.4f")
    bf = by_fold.copy()
    bf["seed"] = bf["seed"].astype("Int64").where(bf["seed"] != NO_SEED)
    bf.to_csv(res / "metrics_by_fold.csv", index=False, float_format="%.4f")
    rd = Path(cfg3["lstm"]["runs_dir"])
    runs = []
    for s in cfg3["lstm"]["seeds"]:
        for k in range(len(folds_l)):
            name = run_name(k, s)
            shutil.copyfile(rd / "preds" / f"{name}.csv", res / "preds" / f"{name}.csv")
            runs.append(json.loads((rd / "info" / f"{name}.json").read_text(encoding="utf-8")))
    try:
        fig_delta(csv, res, cfg3)
    except Exception as e:  # noqa: BLE001 - the figure is optional
        print(f"  fig_delta skipped: {e}")
    commits = {r["git_commit"] for r in runs}
    import torch
    info = {"mode": "cp3", **git, "neuralhydrology": nh_version(), "torch": torch.__version__,
            "packages": package_versions(), "config_cp3": snapshot,
            "lstm_runs_same_commit": len(commits) == 1, "lstm_runs_commits": sorted(map(str, commits)),
            "lstm_runs_all_clean": all(r["git_dirty"] is False for r in runs),
            "lstm_runs": [{k: r[k] for k in ("run", "fold", "seed", "git_commit", "git_dirty", "finished",
                                              "threads", "epochs", "n_train_samples", "seconds")} for r in runs],
            "lstm_total_hours": round(sum(r["seconds"]["total"] for r in runs) / 3600, 2),
            **stats, "rf_seconds": round(stats.get("rf_seconds", 0), 1),
            "runtime_s": round(time.perf_counter() - t_start, 1)}
    (res / "run_info.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    print(f"  LSTM runs: same commit {info['lstm_runs_same_commit']}, all clean {info['lstm_runs_all_clean']}")
    print(f"Done in {time.perf_counter() - t_start:.1f} s. Outputs in {res}/")


if __name__ == "__main__":
    main()
