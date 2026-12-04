"""CP4 Steps 4-6: evaluation on unseen years (hold-out HY2011-2017), unseen zone (basin 569)
and unseen event (largest observed hold-out flow per basin).

Per basin (3 training basins + the zone basin):
    training days = LSTM training target days of the hold-out fold (365-day history, targets
                    <= 2010-09-30), same rule for the zone basin (its local RF / climatology /
                    thresholds; the LSTM never trains on it)
    test days     = hold-out samples (target HY2011-2017) where every LSTM seed has a prediction;
                    all models are scored on these days
    models        = persistence, climatology, RF-A (`rf`; zone: `rf_local`, an upper reference
                    trained on the zone's own record), LSTM v1 (predictions < 0 counted, clipped)
Metrics / bootstrap: CP2 code, bootstrap over the 7 hold-out HY (1000 resamples, seed 0).
Paired deltas: LSTM - RF and RF - persistence (training basins); LSTM - persistence and
LSTM - local RF (zone).

Outputs (results_dir): holdout_H7.csv, table_holdout.md, table_events.md, fig_events.png/.pdf,
zone_attributes.csv, preds/lstm_holdout_s<seed>.csv, run_info.json (section `holdout`).

Usage:
    python -m src.prediction.evaluate_holdout --config configs/cp4.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.models import Climatology, fit_predict_rf, fold_thresholds, persistence_predict
from src.baselines.run_cp2 import package_versions
from src.evaluation.folds import is_holdout
from src.features.build_features import build_samples, load_basin_table
from src.learning.common import lstm_train_issue_dates
from src.learning.export_nh import load_nh_frame
from src.prediction.common import (LABELS, basin_info, cell, check_delta_inputs, git_info_code, load_cp4,
                                   save_fig, summarize, update_run_info)
from src.prediction.export_holdout import basin_lists
from src.prediction.run_holdout_lstm import holdout_cfg3, make_fold, run_name

VAR = "full"
DELTA_METRICS = ["NSE", "CSI_Q95", "CSI_Q99", "peak_bias_Q99"]
MAIN_MODELS = ["persistence", "climatology", "rf", "lstm"]
ZONE_MODELS = ["persistence", "climatology", "lstm", "rf_local"]


def load_holdout_predictions(cfg3h: dict, lead: int) -> tuple[pd.DataFrame, list[dict]]:
    rd = Path(cfg3h["lstm"]["runs_dir"])
    seeds = cfg3h["lstm"]["seeds"]
    missing = [run_name(s) for s in seeds if not (rd / "info" / f"{run_name(s)}.json").exists()]
    if missing:
        raise SystemExit(f"hold-out LSTM runs missing: {missing}. Run `python -m src.prediction.run_holdout_lstm` first.")
    out, infos = [], []
    for s in seeds:
        p = pd.read_csv(rd / "preds" / f"{run_name(s)}.csv", parse_dates=["date"])
        p["seed"] = s
        out.append(p)
        infos.append(json.loads((rd / "info" / f"{run_name(s)}.json").read_text(encoding="utf-8")))
    p = pd.concat(out, ignore_index=True)
    p["basin_id"] = p["basin"].astype(int)
    return p, infos


def run_basin(bid, zone, cfg2, cfg3, cfg3h, cfg4, bcfg, lstm, fold, stats):
    rep = cfg3["matched_rf"]["representation"]
    rf_cfg = cfg2["baselines"]["random_forest"]
    quantiles = cfg2["threshold_quantiles"]
    seeds_l, seeds_rf = cfg3h["lstm"]["seeds"], cfg4["holdout"]["seeds"]
    clip = bool(cfg3["evaluation"]["clip_negative_predictions"])
    dev_last = pd.Timestamp(fold.first_day) - pd.Timedelta(days=1)

    df = load_basin_table(cfg2["processed_dir"], bid)
    s = build_samples(df, cfg2, bcfg["meteo_vars"], basin_id=bid, representations=[rep], allow_holdout=True)
    meta, X = s.meta, s.X[rep].to_numpy()
    y = meta["y"].to_numpy()
    nh = load_nh_frame(cfg3h, bid)
    tr_dates = lstm_train_issue_dates(nh, fold, cfg3h)
    tr = meta.index.isin(tr_dates)
    if tr.sum() != len(tr_dates):
        raise AssertionError(f"basin {bid}: LSTM training days missing from the samples")
    if (meta["target_date"].to_numpy()[tr] > np.datetime64(dev_last)).any():
        raise AssertionError(f"basin {bid}: a training target falls in the hold-out")
    ho = is_holdout(meta, cfg2)
    if (tr & ho).any():
        raise AssertionError(f"basin {bid}: a training day is a hold-out day")
    lb = lstm[lstm.basin_id == bid]
    P = lb.pivot(index="date", columns="seed", values="q_pred").reindex(index=meta.index[ho], columns=seeds_l)
    ok = np.isfinite(P.to_numpy()).all(axis=1)
    te = np.flatnonzero(ho)[ok]
    obs_nh = (lb[lb.seed == seeds_l[0]].set_index("date")["q_obs_t2"].reindex(meta.index[te]).to_numpy())
    if not np.allclose(obs_nh, y[te], rtol=1e-5, atol=1e-4):
        raise AssertionError(f"basin {bid}: NH observed q_t2 differs from q_target(t+2)")
    thr = fold_thresholds(y[tr], quantiles)
    base = pd.DataFrame({"basin_id": bid, "fold": 0, "issue_date": meta.index[te],
                         "target_date": meta["target_date"].to_numpy()[te],
                         "target_hy": meta["target_hy"].to_numpy()[te], "y_obs": y[te],
                         **{f"thr_{q}": thr[q] for q in quantiles}})
    preds = []

    def emit(model, seed, p):
        d = base.copy()
        d.insert(1, "model", model)
        d.insert(2, "representation", VAR)
        d.insert(3, "seed", seed)
        d["y_pred"] = p
        preds.append(d)

    emit("persistence", -1, persistence_predict(meta["q_issue"].to_numpy()[te]))
    clim = Climatology(cfg2["baselines"]["climatology"]["smooth_window_days"]).fit(
        meta["target_date"].to_numpy()[tr], y[tr])
    emit("climatology", -1, clim.predict(meta["target_date"].to_numpy()[te]))
    t0 = time.perf_counter()
    for sd in seeds_rf:
        emit("rf_local" if zone else "rf", sd, fit_predict_rf(rf_cfg, sd, X[tr], y[tr], X[te]))
    stats.setdefault("rf_seconds", {})[str(bid)] = round(time.perf_counter() - t0, 1)
    n_neg = {}
    for sd in seeds_l:
        p = P[sd].to_numpy()[ok].astype(float)
        n_neg[str(sd)] = int((p < 0).sum())
        emit("lstm", sd, np.clip(p, 0, None) if clip else p)
    hy_days = base.groupby("target_hy").size()
    stats.setdefault("per_basin", {})[str(bid)] = {
        "role": "zone (unseen in LSTM training)" if zone else "training basin",
        "n_train_days": int(tr.sum()),
        "train_target_range": [str(pd.Timestamp(meta["target_date"].to_numpy()[tr].min()).date()),
                               str(pd.Timestamp(meta["target_date"].to_numpy()[tr].max()).date())],
        "n_holdout_samples": int(ho.sum()), "n_days_evaluated": len(te),
        "n_days_dropped_no_lstm": int((~ok).sum()), "days_per_hy": {str(k): int(v) for k, v in hy_days.items()},
        "lstm_negative_predictions": n_neg, "thresholds": thr,
        **{f"n_days_above_{q}": int((y[te] > thr[q]).sum()) for q in quantiles}}
    return preds


# ----------------------------------------------------------------------------- tables
def table_holdout(tab: pd.DataFrame, cp3: pd.DataFrame, stats: dict, zone_attr: pd.DataFrame, cfg2: dict,
                  n_seeds: int) -> str:
    metrics = ["NSE", "CSI_Q95", "CSI_Q99", "peak_bias_Q99"]
    head = "| Basin | Model | NSE | CSI@Q95 | CSI@Q99 | peak bias [%] |"
    sep = "|---|---|---|---|---|---|"
    h0, h1 = cfg2["holdout_hy"]

    def block(g, models, deltas, cv=True):
        out = []
        mods = g[g.model.isin(models)]
        best = {m: mods[mods.metric == m].value.round(2 if m != "peak_bias_Q99" else 1)
                for m in metrics}
        best = {m: (v.abs().min() if m == "peak_bias_Q99" else v.max()) for m, v in best.items()}
        b = int(g.basin_id.iloc[0])
        for model in models:
            cells = []
            for m in metrics:
                r = mods[(mods.model == model) & (mods.metric == m)]
                if r.empty:
                    cells.append("n/a")
                    continue
                r = r.iloc[0]
                nd = 1 if m.startswith("peak") else 2
                v = round(r.value, nd)
                is_best = np.isfinite(r.value) and (abs(v) == best[m] if m.startswith("peak") else v == best[m])
                c = cell(r, nd=nd, bold=is_best, signed=m.startswith("peak"))
                if cv:
                    cv_model = model
                    rc = cp3[(cp3.basin_id == b) & (cp3.model == cv_model) & (cp3.metric == m)]
                    if not rc.empty and np.isfinite(rc.value.iloc[0]):
                        c += f" (CV {rc.value.iloc[0]:{'+' if nd == 1 else ''}.{nd}f})"
                cells.append(c)
            out.append(f"| {b} {g.basin_name.iloc[0]} | {LABELS[model]} | " + " | ".join(cells) + " |")
        for dname in deltas:
            dd = g[g.model == dname].set_index("metric")
            if dd.empty:
                continue
            out.append(f"| {b} {g.basin_name.iloc[0]} | {LABELS[dname]} | " + " | ".join(
                cell(dd.loc[m], nd=1 if m.startswith("peak") else 2, signed=True) for m in metrics) + " |")
        return out

    out = [f"# CP4 hold-out - unseen years HY{h0}-{h1} (trained once on HY{cfg2['development_hy'][0]}-"
           f"{cfg2['development_hy'][1]})", "",
           "Value [90 % bootstrap interval over the 7 hold-out hydrological years]; (CV x) = CP3 cross-validation "
           f"value of the same model and metric (results/cp3/results_v1_H7.csv). RF and LSTM: mean of {n_seeds} seeds. All "
           "models scored on the same days, fitted on the same training days (the LSTM's). Best per basin in bold "
           "(peak bias: closest to 0). Δ = paired bootstrap.", "",
           "## Unseen years (training basins)", "", head, sep]
    main = tab[tab.split == "holdout"]
    for _, g in main.groupby("basin_id", sort=False):
        out += block(g, MAIN_MODELS, ["lstm_minus_rf", "rf_minus_persistence"])
    out += ["", "Days scored and exceedance days in the hold-out (thresholds from the training years):", "",
            "| Basin | days | days > Q95 | days > Q99 | Q95 [m3/s] | Q99 [m3/s] | LSTM < 0 (per seed) |",
            "|---|---|---|---|---|---|---|"]
    for b, st in stats["per_basin"].items():
        out.append(f"| {b} | {st['n_days_evaluated']} | {st['n_days_above_Q95']} | {st['n_days_above_Q99']} | "
                   f"{st['thresholds']['Q95']:.2f} | {st['thresholds']['Q99']:.2f} | "
                   f"{', '.join(map(str, st['lstm_negative_predictions'].values()))} |")
    out += ["", "With 7 years and few days above Q99, hold-out CSI@Q99 and peak bias are indicative only: the "
            "intervals are wide and one large event can dominate a year-bootstrap."]
    zone = tab[tab.split == "holdout_zone"]
    if len(zone):
        g = zone
        b = int(g.basin_id.iloc[0])
        out += ["", f"## Unseen zone: basin {b} {g.basin_name.iloc[0]} (not in the LSTM training basins), "
                f"HY{h0}-{h1}", "",
                "The LSTM was trained on 533, 332 and 195 only. Local RF-A is trained on this site's own "
                "HY1982-2010 record: an upper reference, **not** an unseen-zone model (RF-A uses the gauge's own "
                "discharge in m3/s and cannot be moved between basins). Persistence, climatology and thresholds "
                "use the site's own HY1982-2010 record.", "", head, sep]
        out += block(g, ZONE_MODELS, ["lstm_minus_persistence", "lstm_minus_rf_local"], cv=False)
        out += ["", "Static attributes of the zone basin vs. the training-basin range "
                "(outside = the LSTM extrapolates in that attribute):", "",
                "| attribute | zone | training min | training max | inside |", "|---|---|---|---|---|"]
        for _, r in zone_attr.iterrows():
            out.append(f"| {r.attribute} | {r.zone:g} | {r.train_min:g} | {r.train_max:g} | "
                       f"{'yes' if r.inside else '**no**'} |")
    out += ["", "Q95 / Q99 = 95th / 99th percentile of daily discharge (exceeded on ~5 % / ~1 % of days), training "
            "years HY1982-2010. Peak bias = 100 (Σ pred − Σ obs) / Σ obs on days with obs > Q99 [%] "
            "(negative = peaks under-predicted). n/a = undefined (no alert issued)."]
    return "\n".join(out) + "\n"


def zone_attributes(cfg3h: dict, train_ids: list[int], zone_id: int) -> pd.DataFrame:
    a = pd.read_csv(Path(cfg3h["nh_data"]["data_dir"]) / "attributes" / "attributes.csv", index_col=0)
    a.index = a.index.astype(int)
    tr = a.loc[train_ids]
    z = a.loc[zone_id]
    return pd.DataFrame({"attribute": a.columns, "zone": z.values, "train_min": tr.min().values,
                         "train_max": tr.max().values,
                         "inside": ((z >= tr.min()) & (z <= tr.max())).values})


# ----------------------------------------------------------------------------- events
def event_rows(pred: pd.DataFrame, cfg4: dict, train_ids: list[int], info: dict) -> tuple[pd.DataFrame, dict]:
    """Peak = largest observed q_target among hold-out target days (observations only)."""
    rows, windows = [], {}
    w = int(cfg4["events"]["window_days"])
    for b in train_ids:
        g = pred[pred.basin_id == b]
        obs = g[g.model == "persistence"].set_index("target_date")["y_obs"].sort_index()
        peak_day = obs.idxmax()
        if (obs == obs.max()).sum() > 1:
            raise AssertionError(f"basin {b}: the hold-out maximum is not unique")
        mean = (g.groupby(["model", "target_date"]).y_pred.mean().unstack(0))
        thr = {q: float(g[f"thr_{q}"].iloc[0]) for q in ("Q95", "Q99")}
        r = {"basin_id": b, "basin_name": info[b]["name"], "peak_date": peak_day.date(),
             "obs_peak": float(obs.max()), **{f"thr_{q}": v for q, v in thr.items()}}
        for m in ("persistence", "rf", "lstm"):
            p = float(mean.loc[peak_day, m])
            r[f"{m}_pred"] = p
            r[f"{m}_rel_err_pct"] = 100 * (p - r["obs_peak"]) / r["obs_peak"]
            for q in ("Q95", "Q99"):
                r[f"{m}_alert_{q}"] = bool(p > thr[q])
            if m in ("rf", "lstm"):
                per_seed = g[(g.model == m) & (g.target_date == peak_day)].y_pred
                r[f"{m}_seed_min"], r[f"{m}_seed_max"] = float(per_seed.min()), float(per_seed.max())
        rows.append(r)
        lo, hi = peak_day - pd.Timedelta(days=w), peak_day + pd.Timedelta(days=w)
        windows[b] = (obs.loc[lo:hi], mean.loc[lo:hi], thr)
    return pd.DataFrame(rows), windows


def table_events(ev: pd.DataFrame, n_seeds: int) -> str:
    out = ["# CP4 unseen event - largest observed hold-out discharge per basin", "",
           "Event day = the target day with the largest observed q_target in HY2011-2017 (chosen from the "
           "observations only; the event is identified by its date, not named). Forecasts issued 2 days "
           f"earlier (end of day t, target t+2). RF / LSTM = mean of {n_seeds} seeds [seed min-max]. Relative error = "
           "100 (pred − obs) / obs. Alert = forecast > threshold (thresholds from HY1982-2010).", "",
           "| Basin | Peak date | Obs. peak [m3/s] | Q95 / Q99 [m3/s] | Model | Forecast [m3/s] | Rel. error [%] "
           "| Alert Q95 | Alert Q99 |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in ev.iterrows():
        for m in ("persistence", "rf", "lstm"):
            f = f"{r[f'{m}_pred']:.1f}"
            if m in ("rf", "lstm"):
                f += f" [{r[f'{m}_seed_min']:.1f}-{r[f'{m}_seed_max']:.1f}]"
            out.append(f"| {r.basin_id} {r.basin_name} | {r.peak_date} | {r.obs_peak:.1f} | "
                       f"{r.thr_Q95:.1f} / {r.thr_Q99:.1f} | {LABELS[m]} | {f} | {r[f'{m}_rel_err_pct']:+.1f} | "
                       f"{'yes' if r[f'{m}_alert_Q95'] else 'no'} | {'yes' if r[f'{m}_alert_Q99'] else 'no'} |")
    return "\n".join(out) + "\n"


def fig_events(windows: dict, info: dict, res: Path, n_seeds: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    style = {"persistence": ("#E69F00", "--", "Persistence"), "rf": ("#0072B2", "-", f"RF-A (mean of {n_seeds} seeds)"),
             "lstm": ("#009E73", "-", f"LSTM v1 (mean of {n_seeds} seeds)")}
    fig, axes = plt.subplots(1, len(windows), figsize=(7.0, 2.6))
    for ax, (b, (obs, mean, thr)) in zip(np.atleast_1d(axes), windows.items()):
        ax.plot(obs.index, obs.values, color="black", lw=1.6, label="Observed", zorder=5)
        for m, (c, ls, lab) in style.items():
            ax.plot(mean.index, mean[m].values, color=c, ls=ls, lw=1.1, marker="o", ms=2, label=lab)
        ax.axhline(thr["Q95"], color="0.45", lw=0.8, ls=":", label="Q95 (training years)")
        ax.axhline(thr["Q99"], color="0.25", lw=0.8, ls="-.", label="Q99 (training years)")
        ax.set_title(f"{b} {info[b]['name']}", fontsize=7.5)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))
        ax.tick_params(labelsize=6.5)
        ax.set_ylim(bottom=0)
        ax.grid(color="0.92", lw=0.5)
    axes[0].set_ylabel("discharge [m$^3$/s]", fontsize=7)
    for ax in axes:
        ax.set_xlabel("target date (forecast issued 2 days earlier)", fontsize=6.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=6.5, frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save_fig(fig, res, "fig_events")
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="CP4: hold-out, unseen zone and unseen event evaluation")
    ap.add_argument("--config", default="configs/cp4.yaml")
    args = ap.parse_args()
    t_start = time.perf_counter()
    cfg4, cfg3, cfg2, bcfg = load_cp4(args.config)
    git = git_info_code(cfg4["git_code_paths"])
    cfg3h = holdout_cfg3(cfg4, cfg3)
    res = Path(cfg4["results_dir"])
    (res / "preds").mkdir(parents=True, exist_ok=True)
    info = basin_info(bcfg, cfg4)
    train_ids, test_ids = basin_lists(bcfg, cfg4)
    zone_id = int(cfg4["zone"]["id"])
    fold = make_fold(cfg2, cfg3h, bcfg)

    print("[1/4] hold-out LSTM predictions")
    lstm, runs = load_holdout_predictions(cfg3h, int(cfg2["lead_days"]))
    print("[2/4] baselines, RF and LSTM on the hold-out days")
    stats, preds = {}, []
    for bid in test_ids:
        preds += run_basin(bid, bid == zone_id, cfg2, cfg3, cfg3h, cfg4, bcfg, lstm, fold, stats)
        st = stats["per_basin"][str(bid)]
        print(f"  basin {bid}: {st['n_train_days']} training days, {st['n_days_evaluated']} test days "
              f"({st['n_days_dropped_no_lstm']} dropped), > Q95 {st['n_days_above_Q95']}, "
              f"> Q99 {st['n_days_above_Q99']}, LSTM < 0 {st['lstm_negative_predictions']}")
    pred = pd.concat(preds, ignore_index=True)
    check_delta_inputs(pred)

    print("[3/4] metrics + paired bootstrap over the hold-out years")
    hy = tuple(cfg2["holdout_hy"])
    tdef = cfg4["holdout"]["threshold_def"]
    pk = cfg3["evaluation"]["peak_bias_threshold"]
    d_main = [{"name": "lstm_minus_rf", "a": ("lstm", VAR), "b": ("rf", VAR), "metrics": DELTA_METRICS},
              {"name": "rf_minus_persistence", "a": ("rf", VAR), "b": ("persistence", VAR), "metrics": DELTA_METRICS}]
    d_zone = [{"name": "lstm_minus_persistence", "a": ("lstm", VAR), "b": ("persistence", VAR), "metrics": DELTA_METRICS},
              {"name": "lstm_minus_rf_local", "a": ("lstm", VAR), "b": ("rf_local", VAR), "metrics": DELTA_METRICS}]
    tab = pd.concat([
        summarize(pred[pred.basin_id != zone_id], cfg2, hy, d_main, info, "holdout", tdef, pk),
        summarize(pred[pred.basin_id == zone_id], cfg2, hy, d_zone, info, "holdout_zone", tdef, pk)],
        ignore_index=True)

    print("[4/4] writing tables, events and figures")
    ns = len(cfg4["holdout"]["seeds"])
    if len(cfg3h["lstm"]["seeds"]) != ns:
        raise AssertionError("RF and LSTM hold-out seeds differ")
    tab.to_csv(res / "holdout_H7.csv", index=False)
    za = zone_attributes(cfg3h, train_ids, zone_id)
    za.to_csv(res / "zone_attributes.csv", index=False)
    cp3 = pd.read_csv(cfg4["ablation"]["cp3_results"])
    (res / "table_holdout.md").write_text(table_holdout(tab, cp3, stats, za, cfg2, ns), encoding="utf-8")
    ev, windows = event_rows(pred, cfg4, train_ids, info)
    ev.to_csv(res / "events_holdout.csv", index=False)
    (res / "table_events.md").write_text(table_events(ev, ns), encoding="utf-8")
    fig_events(windows, info, res, ns)
    rd = Path(cfg3h["lstm"]["runs_dir"])
    for s in cfg3h["lstm"]["seeds"]:
        shutil.copyfile(rd / "preds" / f"{run_name(s)}.csv", res / "preds" / f"{run_name(s)}.csv")
    import torch
    from src.learning.run_lstm import nh_version
    commits = {r["git_commit"] for r in runs}
    update_run_info(res, "holdout", {
        **git, "neuralhydrology": nh_version(), "torch": torch.__version__, "packages": package_versions(),
        "config_holdout": cfg4["holdout"], "config_zone": cfg4["zone"],
        "train_periods_issue": [[str(a.date()), str(b.date())] for a, b in fold.train_periods],
        "test_period_issue": [str(fold.test_period[0].date()), str(fold.test_period[1].date())],
        "lstm_runs_same_commit": len(commits) == 1, "lstm_runs_commits": sorted(map(str, commits)),
        "lstm_runs_all_clean": all(r["git_dirty"] is False for r in runs),
        "lstm_runs": [{k: r.get(k) for k in ("run", "seed", "git_commit", "git_dirty", "finished", "threads",
                                              "epochs", "n_train_samples", "n_train_samples_per_basin",
                                              "attribute_scaler_from_training_basins_only", "seconds")}
                      for r in runs],
        "lstm_total_hours": round(sum(r["seconds"]["total"] for r in runs) / 3600, 2),
        **stats, "events": ev[["basin_id", "peak_date", "obs_peak"]].astype(str).to_dict(orient="records"),
        "runtime_s": round(time.perf_counter() - t_start, 1)})
    print(f"  LSTM runs: same commit {len(commits) == 1}, all clean {all(r['git_dirty'] is False for r in runs)}")
    print(f"Done in {time.perf_counter() - t_start:.1f} s. Outputs in {res}/")


if __name__ == "__main__":
    main()
