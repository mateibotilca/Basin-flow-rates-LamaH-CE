"""CP4 shared helpers: configs, code-only git state, ablation feature variants, the hold-out
LSTM fold, and the long result table with paired deltas.

Feature variants (configs/cp4.yaml, `ablation`)
    The RF-A columns of a basin must be exactly the union of `feature_groups` (asserted).
    A variant drops whole groups and may add perfect-forecast columns `<var>_lead<k>` =
    value of day t+k (only `perfect_meteo`, an upper bound). Every other column uses days <= t.

Long table (same columns as results/cp3/results_v1_H7.csv + `split`, `variant`)
    point = mean over seeds of the pooled metric; interval = percentiles of the HY-bootstrap
    draws pooled over seeds; Delta rows are paired (same resamples, per draw seed-mean A minus
    seed-mean B). `abs_peak_bias_Q99` Delta = |PB_A| - |PB_B| (negative = A closer to 0).
"""
from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.run_cp2 import evaluate
from src.evaluation import metrics as M
from src.features.build_features import build_features, hy_bounds, load_yaml
from src.learning.common import DAY, LstmFold, dev_target_range, load_cp3
from src.learning.evaluate_cp3 import peak_bias, peak_group_stats

STOCHASTIC = {"rf", "rf_local", "lstm"}
LABELS = {"persistence": "Persistence", "climatology": "Climatology", "rf": "RF-A (matched)",
          "rf_local": "Local RF-A (site seen)", "lstm": "LSTM v1",
          "lstm_minus_rf": "Δ LSTM − RF", "rf_minus_persistence": "Δ RF − persistence",
          "lstm_minus_persistence": "Δ LSTM − persistence", "lstm_minus_rf_local": "Δ LSTM − local RF",
          "delta_vs_full": "Δ variant − full"}
COLUMNS = ["basin_id", "basin_name", "regime", "split", "model", "variant", "metric", "value",
           "ci90_low", "ci90_high", "seed_min", "seed_max", "n_seeds", "n_days", "n_events", "threshold_def"]


# ----------------------------------------------------------------------------- configs
def load_cp4(path: str | Path) -> tuple[dict, dict, dict, dict]:
    """Return (cp4, cp3, cp2, basins) configs."""
    cfg4 = load_yaml(path)
    cfg3, cfg2, bcfg = load_cp3(cfg4["cp3_config"])
    return cfg4, cfg3, cfg2, bcfg


def basin_info(bcfg: dict, cfg4: dict) -> dict[int, dict]:
    """Training basins + the zone basin, keyed by id."""
    info = {int(b["id"]): b for b in bcfg["basins"]}
    z = cfg4["zone"]
    info[int(z["id"])] = {"id": int(z["id"]), "name": z["name"], "regime": z["regime"],
                          "upstream": list(z["upstream"])}
    return info


# ----------------------------------------------------------------------------- git
def split_porcelain(lines: list[str], code_paths: list[str]) -> tuple[list[str], list[str]]:
    """Split `git status --porcelain` lines into (code paths, other paths)."""
    code, other = [], []
    for ln in lines:
        if not ln.strip():
            continue
        path = ln[3:].split(" -> ")[-1].strip().strip('"')
        is_code = any(path == p or path.startswith(p.rstrip("/") + "/") for p in code_paths)
        (code if is_code else other).append(path)
    return code, other


def git_info_code(code_paths: list[str]) -> dict:
    """git_dirty = uncommitted changes under the code paths only; other paths are listed."""
    def run(*args):
        try:
            r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10)
            return r.stdout if r.returncode == 0 else None
        except Exception:  # noqa: BLE001 - git missing is not fatal
            return None
    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=all")
    if status is None:
        return {"git_commit": None, "git_dirty": None, "git_dirty_code_paths": None,
                "git_other_changed_paths": None}
    code, other = split_porcelain(status.splitlines(), code_paths)
    return {"git_commit": commit.strip() if commit else None, "git_dirty": bool(code),
            "git_dirty_rule": f"uncommitted changes under {code_paths}",
            "git_dirty_code_paths": code, "git_other_changed_paths": other}


def update_run_info(res: Path, section: str, data: dict) -> None:
    path = res / "run_info.json"
    info = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    info[section] = data
    path.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")


# ----------------------------------------------------------------------------- ablation variants
def basin_groups(cfg4: dict, basin_id: int) -> dict[str, list[str]]:
    g = cfg4["ablation"]["feature_groups"]
    out = {}
    for name, cols in g.items():
        if isinstance(cols, dict):
            key = basin_id if basin_id in cols else str(basin_id)
            if key not in cols:
                raise KeyError(f"feature group {name!r} has no columns for basin {basin_id}")
            cols = cols[key]
        out[name] = list(cols)
    return out


def check_partition(base_cols: list[str], groups: dict[str, list[str]], basin_id) -> None:
    """The groups must cover the RF-A columns exactly once (no guessed / missing names)."""
    listed = [c for cols in groups.values() for c in cols]
    dup = sorted({c for c in listed if listed.count(c) > 1})
    missing = sorted(set(base_cols) - set(listed))
    unknown = sorted(set(listed) - set(base_cols))
    if dup or missing or unknown:
        raise ValueError(f"basin {basin_id}: feature groups do not partition the RF-A columns: "
                         f"duplicated {dup}, not in any group {missing}, not RF-A columns {unknown}")
    empty = [k for k, v in groups.items() if not v]
    if empty:
        raise ValueError(f"basin {basin_id}: empty feature group(s) {empty} - stop and ask")


def future_columns(spec: dict) -> list[str]:
    return [f"{v}_lead{k}" for v, ks in (spec or {}).items() for k in ks]


def future_features(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Perfect-forecast columns: value of day t+k, indexed by issue date t (upper bound only)."""
    cols = {}
    for v, ks in (spec or {}).items():
        for k in ks:
            if int(k) < 1:
                raise ValueError(f"add_future {v}: lead {k} must be >= 1")
            cols[f"{v}_lead{k}"] = df[v].shift(-int(k))
    return pd.DataFrame(cols, index=df.index)


def variant_columns(base_cols: list[str], cfg4: dict, variant: str, basin_id: int):
    """(kept base columns in original order, dropped columns, added future columns)."""
    groups = basin_groups(cfg4, basin_id)
    check_partition(base_cols, groups, basin_id)
    spec = cfg4["ablation"]["variants"][variant]
    unknown = [g for g in spec.get("drop", []) if g not in groups]
    if unknown:
        raise KeyError(f"variant {variant}: unknown feature groups {unknown}")
    if "calendar" in spec.get("drop", []):
        raise ValueError("calendar features are never dropped")
    dropped = [c for g in spec.get("drop", []) for c in groups[g]]
    kept = [c for c in base_cols if c not in set(dropped)]
    added = future_columns(spec.get("add_future"))
    if added != list(spec.get("columns_added", [])):
        raise ValueError(f"variant {variant}: added columns {added} != columns_added {spec.get('columns_added')}")
    return kept, dropped, added


def variant_matrix(df: pd.DataFrame, cfg2: dict, meteo_vars: list[str], cfg4: dict, variant: str,
                   basin_id: int, rep: str = "A_engineered") -> pd.DataFrame:
    """Full daily feature table of a variant, indexed by issue date (before sample selection)."""
    base = build_features(df, cfg2["representations"][rep], meteo_vars)
    kept, _, added = variant_columns(list(base.columns), cfg4, variant, basin_id)
    X = base[kept]
    if added:
        spec = cfg4["ablation"]["variants"][variant]["add_future"]
        X = pd.concat([X, future_features(df, spec)[added]], axis=1)
    return X


# ----------------------------------------------------------------------------- hold-out fold
def holdout_fold(cfg2: dict, cfg3: dict, data_start) -> LstmFold:
    """One 'fold': train issue dates up to the last development target - lead; test = hold-out."""
    lead = int(cfg2["lead_days"])
    seq = int(cfg3["lstm"]["seq_length"])
    sm = int(cfg2["hydro_year_start_month"])
    t0, t1 = dev_target_range(cfg2)
    h0, h1 = hy_bounds(*cfg2["holdout_hy"], sm)
    if h0 != t1 + DAY:
        raise ValueError(f"hold-out must start the day after the development period ({t1.date()} / {h0.date()})")
    earliest = max(t0 - lead * DAY, pd.Timestamp(data_start) + (seq - 1) * DAY)
    train = [(earliest, t1 - lead * DAY)]
    return LstmFold("holdout", tuple(cfg2["holdout_hy"]), h0, h1, train, (h0 - lead * DAY, h1 - lead * DAY))


def cfg_with_target_range(cfg2: dict, hy_first: int, hy_last: int) -> dict:
    """Copy of the CP2 config whose `development_hy` spans [hy_first, hy_last] (used to export
    hold-out targets and to evaluate / bootstrap over the hold-out years)."""
    c = copy.deepcopy(cfg2)
    c["development_hy"] = [int(hy_first), int(hy_last)]
    return c


# ----------------------------------------------------------------------------- long table
def summarize(pred: pd.DataFrame, cfg2: dict, hy_range: tuple[int, int], deltas: list[dict],
              info: dict[int, dict], split: str, tdef: str, peak_thr: str = "Q99") -> pd.DataFrame:
    """Long table. `pred` needs basin_id, model, representation (= variant), seed, fold,
    target_date, target_hy, y_obs, y_pred, thr_<Q>. `deltas`: dicts with name, a, b
    ((model, variant) pairs) and metrics; a delta is skipped in a basin lacking A or B."""
    cfg_e = cfg_with_target_range(cfg2, *hy_range)
    thr_names = list(cfg2["threshold_quantiles"])
    hy = list(range(hy_range[0], hy_range[1] + 1))
    bs = cfg2["metrics"]["bootstrap"]
    ci = bs["ci"]
    pooled, _, draws = evaluate(pred, cfg_e)
    W = M.bootstrap_weights(len(hy), int(bs["n_resamples"]), int(bs["seed"]))   # same W as evaluate()
    pk = f"peak_bias_{peak_thr}"
    pooled[pk] = np.nan
    for key, g in pred.groupby(["basin_id", "model", "representation", "seed"], sort=False):
        G = peak_group_stats(g, peak_thr, hy)
        sel = ((pooled.basin_id == key[0]) & (pooled.model == key[1])
               & (pooled.representation == key[2]) & (pooled.seed == key[3]))
        pooled.loc[sel, pk] = float(peak_bias(G.sum(0)))
        draws[key][pk] = peak_bias(W @ G)
    names = M.metric_names(thr_names) + [pk]

    def n_events(metric, g):
        if metric == pk or metric == f"abs_{pk}":
            return int(g[f"n_exceed_days_{peak_thr}"].iloc[0])
        for t in thr_names:
            if metric.endswith(f"_{t}"):
                return int(g[f"n_exceed_days_{t}"].iloc[0])
        return np.nan

    rows = []
    for (b, model, var), g in pooled.groupby(["basin_id", "model", "representation"], sort=False):
        stoch = model in STOCHASTIC
        for m in names:
            d = np.concatenate([draws[(b, model, var, s)][m] for s in g.seed])
            lo, hi = M.percentile_interval(d, ci)
            rows.append({"basin_id": b, "model": model, "variant": var, "metric": m,
                         "value": float(g[m].mean()), "ci90_low": lo, "ci90_high": hi,
                         "seed_min": float(g[m].min()) if stoch else np.nan,
                         "seed_max": float(g[m].max()) if stoch else np.nan,
                         "n_seeds": len(g) if stoch else 0, "n_days": int(g.n_days.iloc[0]),
                         "n_events": n_events(m, g)})
    for b, gb in pooled.groupby("basin_id", sort=False):
        for d in deltas:
            ga = gb[(gb.model == d["a"][0]) & (gb.representation == d["a"][1])]
            gr = gb[(gb.model == d["b"][0]) & (gb.representation == d["b"][1])]
            if ga.empty or gr.empty:
                continue
            for m in d["metrics"]:
                absolute = m.startswith("abs_")
                base = m[4:] if absolute else m
                da = np.mean([draws[(b, *d["a"], s)][base] for s in ga.seed], axis=0)
                db = np.mean([draws[(b, *d["b"], s)][base] for s in gr.seed], axis=0)
                pa, pb = float(ga[base].mean()), float(gr[base].mean())
                if absolute:
                    da, db, pa, pb = np.abs(da), np.abs(db), abs(pa), abs(pb)
                lo, hi = M.percentile_interval(da - db, ci)
                rows.append({"basin_id": b, "model": d["name"], "variant": d["a"][1], "metric": m,
                             "value": pa - pb, "ci90_low": lo, "ci90_high": hi,
                             "seed_min": np.nan, "seed_max": np.nan,
                             "n_seeds": max(len(ga), len(gr)) if (d["a"][0] in STOCHASTIC or d["b"][0] in STOCHASTIC) else 0,
                             "n_days": int(ga.n_days.iloc[0]), "n_events": n_events(m, ga)})
    out = pd.DataFrame(rows)
    out["basin_name"] = out.basin_id.map(lambda i: info[int(i)]["name"])
    out["regime"] = out.basin_id.map(lambda i: info[int(i)]["regime"])
    out["split"] = split
    out["threshold_def"] = np.where(out.metric.str.contains("_Q"), tdef, "")
    return out[COLUMNS]


def check_delta_inputs(pred: pd.DataFrame) -> None:
    """Paired deltas need every model of a basin scored on identical target days."""
    for b, g in pred.groupby("basin_id"):
        sets = {k: frozenset(gg.target_date) for k, gg in g.groupby(["model", "representation", "seed"])}
        first = next(iter(sets.values()))
        bad = [k for k, s in sets.items() if s != first]
        if bad:
            raise AssertionError(f"basin {b}: models scored on different days: {bad}")


# ----------------------------------------------------------------------------- formatting
def cell(r, nd: int = 2, bold: bool = False, signed: bool = False) -> str:
    if r is None or not np.isfinite(r["value"]):
        return "n/a"
    f = f"{{:{'+' if signed else ''}.{nd}f}}"
    v = f.format(r["value"])
    if bold:
        v = f"**{v}**"
    if np.isfinite(r["ci90_low"]) and np.isfinite(r["ci90_high"]):
        v += f" [{f.format(r['ci90_low'])}, {f.format(r['ci90_high'])}]"
    return v


def save_fig(fig, res: Path, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(res / f"{stem}.{ext}", bbox_inches="tight", dpi=300)
