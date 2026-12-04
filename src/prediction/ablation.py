"""CP4 Step 3: RF source ablation on the development folds (no hold-out).

Protocol = matched RF of CP3: 6 blocked folds of HY1982-2010; training days = the LSTM training
target days of each fold (src.learning.common.lstm_train_issue_dates on the CP3 NH export);
test days = the CP3 evaluation days (CP2 test days where every LSTM seed has a prediction, read
from results/cp3/preds); thresholds fitted on the training days; CP2 RF hyper-parameters; the
seeds of `ablation.seeds`. One RF per variant (configs/cp4.yaml, `ablation.variants`).

Checks: the feature groups partition the RF-A columns of every basin; `perfect_meteo` columns
have no NaN on the sample days (so training / test days are those of `full`); `full` reproduces
the rf rows of results/cp3/results_v1_H7.csv (every metric, point, interval and seed range).

Outputs (results_dir): ablation_H7.csv, ablation_columns.csv, table_ablation.md,
fig_ablation.png/.pdf, run_info.json (section `ablation`).

Usage:
    python -m src.prediction.ablation --config configs/cp4.yaml
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.models import fit_predict_rf, fold_thresholds
from src.baselines.run_cp2 import package_versions
from src.evaluation.folds import make_folds
from src.features.build_features import build_samples, load_basin_table
from src.learning.common import lstm_folds, lstm_train_issue_dates
from src.learning.export_nh import load_nh_frame
from src.prediction.common import (LABELS, basin_info, cell, check_delta_inputs, git_info_code, load_cp4,
                                   save_fig, summarize, update_run_info, variant_columns, variant_matrix)

DELTA_LABELS = {"NSE": "Δ NSE", "CSI_Q95": "Δ CSI@Q95", "CSI_Q99": "Δ CSI@Q99",
                "peak_bias_Q99": "Δ peak bias [pp]", "abs_peak_bias_Q99": "Δ |peak bias| [pp]"}


def load_cp3_test_predictions(pred_dir: Path, n_folds: int, seeds: list[int]) -> pd.DataFrame:
    out = []
    for s in seeds:
        for k in range(n_folds):
            p = pd.read_csv(pred_dir / f"lstm_f{k}_s{s}.csv", parse_dates=["date"])
            p["fold"], p["seed"] = k, s
            out.append(p)
    p = pd.concat(out, ignore_index=True)
    p["basin_id"] = p["basin"].astype(int)
    return p


def run_basin(b, cfg2, cfg3, cfg4, bcfg, lstm, folds_l, stats):
    rep = cfg3["matched_rf"]["representation"]
    rf_cfg = cfg2["baselines"]["random_forest"]
    quantiles = cfg2["threshold_quantiles"]
    seeds_l, seeds = cfg3["lstm"]["seeds"], cfg4["ablation"]["seeds"]
    variants = list(cfg4["ablation"]["variants"])
    bid = int(b["id"])

    df = load_basin_table(cfg2["processed_dir"], bid)
    s = build_samples(df, cfg2, bcfg["meteo_vars"], basin_id=bid, representations=[rep])
    meta = s.meta
    y = meta["y"].to_numpy()
    base_cols = list(s.X[rep].columns)
    X, cols = {}, []
    for v in variants:
        kept, dropped, added = variant_columns(base_cols, cfg4, v, bid)
        Xv = variant_matrix(df, cfg2, bcfg["meteo_vars"], cfg4, v, bid, rep).reindex(meta.index)
        if Xv.isna().any().any():
            bad = Xv.columns[Xv.isna().any()].tolist()
            raise AssertionError(f"basin {bid} variant {v}: NaN on sample days in {bad} "
                                 "(would change the training / evaluation days)")
        if v == "full" and not np.array_equal(Xv.to_numpy(), s.X[rep].to_numpy()):
            raise AssertionError(f"basin {bid}: variant `full` differs from the CP3 RF-A matrix")
        X[v] = Xv.to_numpy()
        cols.append({"basin_id": bid, "variant": v, "n_features": Xv.shape[1],
                     "dropped": " ".join(dropped), "added": " ".join(added)})

    nh = load_nh_frame(cfg3, bid)
    folds2 = make_folds(meta, cfg2, "blocked")
    lb = lstm[lstm.basin_id == bid]
    preds = []
    for f2, fl in zip(folds2, folds_l):
        k = f2.fold_id
        tr_dates = lstm_train_issue_dates(nh, fl, cfg3)
        tr = meta.index.isin(tr_dates)
        if tr.sum() != len(tr_dates) or (tr & f2.test).any():
            raise AssertionError(f"basin {bid} fold {k}: matched training days inconsistent")
        P = (lb[lb.fold == k].pivot(index="date", columns="seed", values="q_pred")
             .reindex(index=meta.index[f2.test], columns=seeds_l))
        ok = np.isfinite(P.to_numpy()).all(axis=1)
        te = np.flatnonzero(f2.test)[ok]
        thr = fold_thresholds(y[tr], quantiles)
        base = pd.DataFrame({"basin_id": bid, "fold": k, "issue_date": meta.index[te],
                             "target_date": meta["target_date"].to_numpy()[te],
                             "target_hy": meta["target_hy"].to_numpy()[te], "y_obs": y[te],
                             **{f"thr_{q}": thr[q] for q in quantiles}})
        t0 = time.perf_counter()
        for v in variants:
            for sd in seeds:
                d = base.copy()
                d.insert(1, "model", "rf")
                d.insert(2, "representation", v)
                d.insert(3, "seed", sd)
                d["y_pred"] = fit_predict_rf(rf_cfg, sd, X[v][tr], y[tr], X[v][te])
                preds.append(d)
        stats.setdefault("rf_seconds_per_basin", {})[str(bid)] = round(
            stats.get("rf_seconds_per_basin", {}).get(str(bid), 0) + time.perf_counter() - t0, 1)
        print(f"    fold {k}: {int(tr.sum())} training days, {len(te)} test days")
    n_days = sum(len(p) for p in preds) // (len(variants) * len(seeds))
    stats.setdefault("test_days_evaluated", {})[str(bid)] = n_days
    return preds, cols


def check_full_matches_cp3(tab: pd.DataFrame, cp3_csv: Path) -> int:
    """Every rf metric of CP3 (value, interval, seed range) must be reproduced by `full`."""
    c3 = pd.read_csv(cp3_csv)
    c3 = c3[c3.model == "rf"].set_index(["basin_id", "metric"])
    full = tab[(tab.model == "rf") & (tab.variant == "full")].set_index(["basin_id", "metric"])
    n = 0
    for key, r in c3.iterrows():
        if key not in full.index:
            raise AssertionError(f"`full` has no row for {key}")
        f = full.loc[key]
        for col in ["value", "ci90_low", "ci90_high", "seed_min", "seed_max", "n_days"]:
            a, b = float(r[col]), float(f[col])
            if not ((np.isnan(a) and np.isnan(b)) or np.isclose(a, b, rtol=1e-9, atol=1e-12)):
                raise AssertionError(f"`full` does not reproduce CP3 rf {key} {col}: {b!r} vs CP3 {a!r}")
            n += 1
    return n


def table_markdown(tab: pd.DataFrame, cfg4: dict, cfg2: dict) -> str:
    v_all = list(cfg4["ablation"]["variants"])
    upper = [v for v in v_all if cfg4["ablation"]["variants"][v].get("upper_bound")]
    main = [v for v in v_all if v != "full" and v not in upper]
    metrics = ["NSE", "CSI_Q95", "CSI_Q99", "peak_bias_Q99"]
    d = tab[tab.model == "delta_vs_full"]
    full = tab[(tab.model == "rf") & (tab.variant == "full")]
    nb = len(cfg2["folds"]["blocks"])
    ns = len(cfg4["ablation"]["seeds"])
    head = "| Basin | Variant | " + " | ".join(DELTA_LABELS[m] for m in metrics) + " |"
    sep = "|---|---|" + "---|" * len(metrics)

    def rows(variants):
        out = []
        for b, g in d.groupby("basin_id", sort=False):
            for v in variants:
                gg = g[g.variant == v].set_index("metric")
                out.append(f"| {b} {g.basin_name.iloc[0]} | `{v}` | " + " | ".join(
                    cell(gg.loc[m], nd=1 if m.startswith("peak") else 2, signed=True) for m in metrics) + " |")
        return out

    out = [f"# CP4 source ablation - RF-A, development HY{cfg2['development_hy'][0]}-{cfg2['development_hy'][1]} "
           f"({nb} blocked folds, matched CP3 protocol)", "",
           f"Δ = variant − full, paired bootstrap over hydrological years [90 % interval]; RF mean of {ns} seeds. "
           "Peak bias in percentage points (pp); negative Δ peak bias = peaks more under-predicted.", "",
           "**Reference (`full` = CP3 matched RF):**", "",
           "| Basin | NSE | CSI@Q95 | CSI@Q99 | peak bias [%] |", "|---|---|---|---|---|"]
    for b, g in full.groupby("basin_id", sort=False):
        gg = g.set_index("metric")
        out.append(f"| {b} {g.basin_name.iloc[0]} | " + " | ".join(
            cell(gg.loc[m], nd=1 if m.startswith("peak") else 2) for m in metrics) + " |")
    out += ["", "**Main block - sources removed:**", "", head, sep, *rows(main)]
    if upper:
        out += ["", "**Upper bound (perfect future meteo from the reanalysis; never a main result):**", "",
                head + " Δ abs PB [pp] |", sep + "---|"]
        for b, g in d.groupby("basin_id", sort=False):
            for v in upper:
                gg = g[g.variant == v].set_index("metric")
                out.append(f"| {b} {g.basin_name.iloc[0]} | `{v}` | " + " | ".join(
                    cell(gg.loc[m], nd=1 if "peak" in m else 2, signed=True)
                    for m in metrics + ["abs_peak_bias_Q99"]) + " |")
    n_int = len(main + upper) * d.basin_id.nunique() * len(metrics)
    out += ["",
            "Variants: `no_meteo` drops all ERA5-Land features (prec, 2m_temp_*, swe, volsw_123); `no_forcing` "
            "prec and 2m_temp_mean/min/max; `no_states` swe and volsw_123; `no_upstream` all q_up_* features; "
            "`no_own_q` the own-gauge q_target lags and dq_target_1; `perfect_meteo` adds prec and 2m_temp_mean "
            "of days t+1 and t+2. Exact columns: ablation_columns.csv. The calendar features doy_sin / doy_cos "
            "stay in every variant. Static attributes are used only by the LSTM, so they are not ablated here. "
            f"{n_int} intervals are shown: at 90 % a few may exclude 0 by chance. "
            "Q95 / Q99 = 95th / 99th percentile of daily discharge (exceeded on ~5 % / ~1 % of days), training "
            "years of each fold; peak bias = 100 (Σ pred − Σ obs) / Σ obs on days with obs > Q99."]
    return "\n".join(out) + "\n"


def fig_ablation(tab: pd.DataFrame, cfg4: dict, res: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = tab[tab.model == "delta_vs_full"]
    v_all = [v for v in cfg4["ablation"]["variants"] if v != "full"]
    upper = [v for v in v_all if cfg4["ablation"]["variants"][v].get("upper_bound")]
    order = [v for v in v_all if v not in upper] + upper
    metrics = ["NSE", "CSI_Q95", "CSI_Q99", "peak_bias_Q99"]
    basins = list(dict.fromkeys(d.basin_id))
    names = d.drop_duplicates("basin_id").set_index("basin_id").basin_name
    colors = ["#0072B2", "#E69F00", "#009E73"]          # Okabe-Ito
    markers = ["o", "s", "^"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.9), sharey=True)
    for ax, m in zip(axes, metrics):
        for i, b in enumerate(basins):
            dm = d[(d.basin_id == b) & (d.metric == m)].set_index("variant").reindex(order)
            yy = np.arange(len(order)) + (i - 1) * 0.22
            ax.errorbar(dm.value, yy, xerr=[dm.value - dm.ci90_low, dm.ci90_high - dm.value], fmt=markers[i],
                        ms=3, capsize=1.5, lw=0.9, color=colors[i],
                        label=f"{b} {names[b].split(' at ')[0]}")
        ax.axvline(0, color="0.3", lw=0.8)
        if upper:
            ax.axhline(len(order) - len(upper) - 0.5, color="0.6", lw=0.6, ls="--")
        ax.set_xlabel(DELTA_LABELS[m].replace("Δ ", "Δ ") + ("" if "peak" in m else " [-]"), fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.grid(axis="x", color="0.92", lw=0.5)
    axes[0].set_yticks(range(len(order)), [f"{v}\n(upper bound)" if v in upper else v for v in order], fontsize=6.5)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("ablation variant (Δ = variant − full)", fontsize=7)
    axes[0].legend(fontsize=6, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(2.3, 1.16))
    fig.tight_layout()
    save_fig(fig, res, "fig_ablation")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="CP4: RF source ablation on the development folds")
    ap.add_argument("--config", default="configs/cp4.yaml")
    args = ap.parse_args()
    t_start = time.perf_counter()
    cfg4, cfg3, cfg2, bcfg = load_cp4(args.config)
    git = git_info_code(cfg4["git_code_paths"])           # before writing anything
    res = Path(cfg4["results_dir"])
    res.mkdir(parents=True, exist_ok=True)
    info = basin_info(bcfg, cfg4)
    first = min(load_nh_frame(cfg3, b["id"]).index.min() for b in bcfg["basins"])
    folds_l = lstm_folds(cfg2, cfg3, first)
    lstm = load_cp3_test_predictions(Path(cfg4["ablation"]["cp3_preds_dir"]), len(folds_l), cfg3["lstm"]["seeds"])
    print(f"Source ablation: {len(cfg4['ablation']['variants'])} variants x seeds {cfg4['ablation']['seeds']} "
          f"x {len(folds_l)} folds x {len(bcfg['basins'])} basins (git dirty: {git['git_dirty']})")

    stats, preds, cols = {}, [], []
    for b in bcfg["basins"]:
        print(f"  basin {b['id']}")
        p, c = run_basin(b, cfg2, cfg3, cfg4, bcfg, lstm, folds_l, stats)
        preds += p
        cols += c
    pred = pd.concat(preds, ignore_index=True)
    check_delta_inputs(pred)

    print("  metrics + paired HY bootstrap")
    deltas = [{"name": "delta_vs_full", "a": ("rf", v), "b": ("rf", "full"),
               "metrics": cfg4["ablation"]["delta_metrics"]}
              for v in cfg4["ablation"]["variants"] if v != "full"]
    tab = summarize(pred, cfg2, tuple(cfg2["development_hy"]), deltas, info, "dev_cv",
                    cfg3["evaluation"]["threshold_def"], cfg3["evaluation"]["peak_bias_threshold"])
    n_checked = check_full_matches_cp3(tab, Path(cfg4["ablation"]["cp3_results"]))
    print(f"  sanity check: `full` reproduces CP3 matched RF ({n_checked} numbers checked)")

    tab.to_csv(res / "ablation_H7.csv", index=False)
    pd.DataFrame(cols).to_csv(res / "ablation_columns.csv", index=False)
    (res / "table_ablation.md").write_text(table_markdown(tab, cfg4, cfg2), encoding="utf-8")
    fig_ablation(tab, cfg4, res)
    update_run_info(res, "ablation", {
        **git, "packages": package_versions(), "config_ablation": copy.deepcopy(cfg4["ablation"]),
        "cp3_check_numbers": n_checked, **stats,
        "rf_seconds": round(sum(stats["rf_seconds_per_basin"].values()), 1),
        "runtime_s": round(time.perf_counter() - t_start, 1)})
    print(f"Done in {time.perf_counter() - t_start:.1f} s. Outputs in {res}/ "
          "(ablation_H7.csv, ablation_columns.csv, table_ablation.md, fig_ablation, run_info.json)")


if __name__ == "__main__":
    main()
