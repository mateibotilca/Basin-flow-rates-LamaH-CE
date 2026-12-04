"""CP4 tests: ablation columns, causality of the variants, hold-out fold, zone basin,
code-only git state, paired deltas and the pivot rules (run: `pytest -q`)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.build_features import build_features, load_yaml
from src.prediction.common import (basin_groups, check_partition, holdout_fold, split_porcelain, summarize,
                                   variant_columns, variant_matrix)
from tests.test_cp2 import METEO, synthetic_basin

ROOT = Path(__file__).resolve().parents[1]
CFG4 = load_yaml(ROOT / "configs" / "cp4.yaml")
CFG3 = load_yaml(ROOT / CFG4["cp3_config"])
CFG2 = load_yaml(ROOT / CFG3["cp2_config"])
BCFG = load_yaml(ROOT / CFG2["basins_config"])
REP = CFG3["matched_rf"]["representation"]
VARIANTS = list(CFG4["ablation"]["variants"])
LEAD = int(CFG2["lead_days"])


def basin_frame(basin: dict, seed: int = 0) -> pd.DataFrame:
    """Synthetic table with this basin's real upstream column names (q_up_<id>)."""
    df = synthetic_basin(seed=seed)
    return df.rename(columns={"q_up_11": f"q_up_{basin['upstream'][0]}", "q_up_12": f"q_up_{basin['upstream'][1]}"})


@pytest.fixture(scope="module", params=BCFG["basins"], ids=lambda b: str(b["id"]))
def basin(request):
    return request.param


# ----------------------------------------------------------------------------- 1 ablation columns
def test_groups_partition_the_real_rf_columns(basin):
    df = basin_frame(basin)
    cols = list(build_features(df, CFG2["representations"][REP], METEO).columns)
    check_partition(cols, basin_groups(CFG4, basin["id"]), basin["id"])     # raises on any mismatch


def test_dropped_columns_match_the_config(basin):
    df = basin_frame(basin)
    cols = list(build_features(df, CFG2["representations"][REP], METEO).columns)
    groups = basin_groups(CFG4, basin["id"])
    for v, spec in CFG4["ablation"]["variants"].items():
        kept, dropped, added = variant_columns(cols, CFG4, v, basin["id"])
        assert dropped == [c for g in spec.get("drop", []) for c in groups[g]]
        assert set(kept) | set(dropped) == set(cols) and not set(kept) & set(dropped)
        assert added == list(spec.get("columns_added", []))
        X = variant_matrix(df, CFG2, METEO, CFG4, v, basin["id"], REP)
        assert list(X.columns) == kept + added
    full = variant_matrix(df, CFG2, METEO, CFG4, "full", basin["id"], REP)
    assert list(full.columns) == cols                         # `full` = CP3 RF-A, same order


def test_expected_groups_are_dropped():
    b = BCFG["basins"][0]
    cols = list(build_features(basin_frame(b), CFG2["representations"][REP], METEO).columns)
    _, d, _ = variant_columns(cols, CFG4, "no_meteo", b["id"])
    meteo_cols = {c for c in cols if any(v in c for v in METEO)}
    assert set(d) == meteo_cols and len(meteo_cols) == 14
    for v in METEO:
        assert any(v in c for c in d), v
    _, d, _ = variant_columns(cols, CFG4, "no_upstream", b["id"])
    assert d and all(c.startswith("q_up_") for c in d) and not any(c.startswith("q_up_") for c in
                                                                   variant_columns(cols, CFG4, "no_upstream", b["id"])[0])
    _, d, _ = variant_columns(cols, CFG4, "no_own_q", b["id"])
    assert set(d) == {c for c in cols if c.startswith("q_target_lag")} | {"dq_target_1"}


def test_only_perfect_meteo_reads_days_after_t(basin):
    """Perturb every series on days > t: only perfect_meteo's row t may change."""
    df = basin_frame(basin, seed=3)
    t = pd.Timestamp("1995-06-15")
    pert = df.copy()
    after = pert.index > t
    pert.loc[after] = pert.loc[after] * 1.7 + 3.0
    changed = []
    for v in VARIANTS:
        a = variant_matrix(df, CFG2, METEO, CFG4, v, basin["id"], REP).loc[t]
        b = variant_matrix(pert, CFG2, METEO, CFG4, v, basin["id"], REP).loc[t]
        if not np.allclose(a.to_numpy(float), b.to_numpy(float), equal_nan=True):
            changed.append(v)
    upper = [v for v, s in CFG4["ablation"]["variants"].items() if s.get("upper_bound")]
    assert changed == upper == ["perfect_meteo"]


def test_perfect_meteo_columns_are_values_of_t_plus_k():
    b = BCFG["basins"][0]
    df = basin_frame(b)
    X = variant_matrix(df, CFG2, METEO, CFG4, "perfect_meteo", b["id"], REP)
    t = pd.Timestamp("2001-03-10")
    for k in (1, 2):
        assert X.at[t, f"prec_lead{k}"] == df.at[t + pd.Timedelta(days=k), "prec"]
        assert X.at[t, f"2m_temp_mean_lead{k}"] == df.at[t + pd.Timedelta(days=k), "2m_temp_mean"]


def test_bad_feature_groups_are_rejected():
    b = BCFG["basins"][0]
    cols = list(build_features(basin_frame(b), CFG2["representations"][REP], METEO).columns)
    bad = copy.deepcopy(CFG4)
    bad["ablation"]["feature_groups"]["states"].append("not_a_column")
    with pytest.raises(ValueError):
        variant_columns(cols, bad, "full", b["id"])
    bad = copy.deepcopy(CFG4)
    bad["ablation"]["feature_groups"]["states"].remove("dswe_3")
    with pytest.raises(ValueError):
        variant_columns(cols, bad, "full", b["id"])


# ----------------------------------------------------------------------------- 2 hold-out fold / zone
def test_holdout_fold_trains_only_on_development_targets():
    f = holdout_fold(CFG2, CFG3, pd.Timestamp("1981-01-01"))
    last_train_target = max(e for _, e in f.train_periods) + pd.Timedelta(days=LEAD)
    assert last_train_target == pd.Timestamp("2010-09-30")
    assert f.first_day == pd.Timestamp("2010-10-01") and f.last_day == pd.Timestamp("2017-09-30")
    assert f.test_period == (pd.Timestamp("2010-09-29"), pd.Timestamp("2017-09-28"))
    first_train_issue = min(s for s, _ in f.train_periods)
    assert first_train_issue == pd.Timestamp("1981-01-01") + pd.Timedelta(days=int(CFG3["lstm"]["seq_length"]) - 1)


def test_zone_basin_is_test_only():
    from src.prediction.export_holdout import basin_lists
    train, test = basin_lists(BCFG, CFG4)
    z = int(CFG4["zone"]["id"])
    assert z not in train and z in test and set(train) < set(test)
    reserve = copy.deepcopy(BCFG)
    reserve["basins"].append({"id": z, "upstream": [1, 2]})
    with pytest.raises(ValueError):
        basin_lists(reserve, CFG4)


def test_holdout_cfg3_changes_only_paths():
    from src.prediction.run_holdout_lstm import holdout_cfg3
    c = holdout_cfg3(CFG4, CFG3)
    for k in CFG3["lstm"]:
        if k not in ("runs_dir", "seeds"):
            assert c["lstm"][k] == CFG3["lstm"][k], k
    assert c["nh_data"]["data_dir"] != CFG3["nh_data"]["data_dir"]
    assert c["nh_data"]["dynamic_inputs"] == CFG3["nh_data"]["dynamic_inputs"]
    assert c["nh_data"]["static_attributes"] == CFG3["nh_data"]["static_attributes"]


def test_nh_config_uses_the_test_basin_file(tmp_path):
    from src.prediction.run_holdout_lstm import holdout_cfg3
    from src.learning.run_lstm import nh_config
    f = holdout_fold(CFG2, CFG3, pd.Timestamp("1981-01-01"))
    c = nh_config(holdout_cfg3(CFG4, CFG3), f, 0, tmp_path)
    assert c["train_basin_file"].endswith("basins.txt") and c["test_basin_file"].endswith("basins_test.txt")
    c3 = nh_config(CFG3, f, 0, tmp_path)                       # CP3 behaviour unchanged
    assert c3["test_basin_file"] == c3["train_basin_file"]


# ----------------------------------------------------------------------------- 3 git
def test_git_dirty_counts_code_paths_only():
    lines = [" M src/prediction/common.py", "?? results/cp4/ablation_H7.csv", "?? paper/methods_draft.md",
             "R  configs/a.yaml -> configs/b.yaml", " M requirements.txt", "?? srcx/file.py"]
    code, other = split_porcelain(lines, ["src", "tests", "configs", "requirements.txt"])
    assert code == ["src/prediction/common.py", "configs/b.yaml", "requirements.txt"]
    assert other == ["results/cp4/ablation_H7.csv", "paper/methods_draft.md", "srcx/file.py"]
    assert split_porcelain(["?? results/x.csv"], ["src"])[0] == []


# ----------------------------------------------------------------------------- 4 summary / deltas
def _toy_pred(n_hy=7, seed=0):
    rng = np.random.default_rng(seed)
    hy = np.repeat(np.arange(2011, 2011 + n_hy), 200)
    dates = pd.date_range("2010-10-01", periods=hy.size, freq="D")
    y = rng.gamma(2, 5, hy.size)
    rows = []
    for model, var, s, p in [("rf", "full", 0, y + rng.normal(0, 3, y.size)),
                             ("rf", "full", 1, y + rng.normal(0, 3, y.size)),
                             ("rf", "copy", 0, None), ("rf", "copy", 1, None),
                             ("persistence", "full", -1, y * 0.8)]:
        rows.append(pd.DataFrame({"basin_id": 533, "model": model, "representation": var, "seed": s, "fold": 0,
                                  "target_date": dates, "target_hy": hy, "y_obs": y, "y_pred": p,
                                  "thr_Q95": np.quantile(y, 0.95), "thr_Q99": np.quantile(y, 0.99)}))
    for i in (2, 3):                                           # "copy" = identical to "full" seed by seed
        rows[i]["y_pred"] = rows[i - 2]["y_pred"].to_numpy()
    return pd.concat(rows, ignore_index=True)


def test_paired_delta_of_identical_variants_is_exactly_zero():
    info = {533: {"name": "x", "regime": "y"}}
    deltas = [{"name": "delta_vs_full", "a": ("rf", "copy"), "b": ("rf", "full"),
               "metrics": ["NSE", "CSI_Q95", "peak_bias_Q99", "abs_peak_bias_Q99"]}]
    t = summarize(_toy_pred(), CFG2, (2011, 2017), deltas, info, "holdout", "def")
    d = t[t.model == "delta_vs_full"]
    assert len(d) == 4 and (d.value == 0).all() and (d.ci90_low == 0).all() and (d.ci90_high == 0).all()
    assert set(t.columns) >= {"split", "variant"} and (t.split == "holdout").all()


def test_abs_peak_bias_delta_sign():
    info = {533: {"name": "x", "regime": "y"}}
    pred = _toy_pred()
    m = (pred.model == "rf") & (pred.representation == "copy")
    pred.loc[m, "y_pred"] = pred.loc[m, "y_obs"]                # perfect -> |PB| = 0
    deltas = [{"name": "d", "a": ("rf", "copy"), "b": ("persistence", "full"),
               "metrics": ["peak_bias_Q99", "abs_peak_bias_Q99"]}]
    t = summarize(pred, CFG2, (2011, 2017), deltas, info, "holdout", "def")

    def one(model, metric, col="value"):
        r = t[(t.model == model) & (t.metric == metric)]
        assert len(r) == 1
        return float(r[col].iloc[0])

    assert one("persistence", "peak_bias_Q99") == pytest.approx(-20.0)
    assert one("d", "peak_bias_Q99") == pytest.approx(20.0)
    assert one("d", "abs_peak_bias_Q99") == pytest.approx(-20.0)
    assert one("d", "abs_peak_bias_Q99", "ci90_high") < 0


# ----------------------------------------------------------------------------- 5 pivot rules
def _row(b, model, metric, value, lo=np.nan, hi=np.nan, variant="full", split="holdout"):
    return {"basin_id": b, "model": model, "metric": metric, "value": value, "ci90_low": lo, "ci90_high": hi,
            "variant": variant, "split": split}


def test_pivot_rules_on_toy_tables(tmp_path):
    from src.evaluation.pivot_check import check
    basins = [533, 332, 195]
    ho = []
    for b, (rf_nse, p_nse, rf_csi, p_csi) in zip(basins, [(0.9, 0.8, 0.5, 0.5), (0.4, 0.1, 0.3, 0.35), (0.3, -0.1, 0.25, 0.2)]):
        ho += [_row(b, "rf", "NSE", rf_nse), _row(b, "persistence", "NSE", p_nse),
               _row(b, "rf", "CSI_Q95", rf_csi), _row(b, "persistence", "CSI_Q95", p_csi),
               _row(b, "rf", "CSI_Q99", 0.1), _row(b, "persistence", "CSI_Q99", 0.2),
               _row(b, "lstm_minus_rf", "NSE", 0.01, 0.001, 0.02), _row(b, "lstm_minus_rf", "CSI_Q95", 0.0, -0.1, 0.1)]
    ho += [_row(569, "lstm", "NSE", 0.7, split="holdout_zone"), _row(569, "persistence", "NSE", 0.6, split="holdout_zone"),
           _row(569, "lstm", "CSI_Q95", 0.3, split="holdout_zone"),
           _row(569, "persistence", "CSI_Q95", 0.4, split="holdout_zone")]
    ab = []
    for b in basins:
        ab += [_row(b, "delta_vs_full", "CSI_Q99", 0.1, 0.05, 0.2, "perfect_meteo", "dev_cv"),
               _row(b, "delta_vs_full", "abs_peak_bias_Q99", 1.0, -1.0, 3.0, "perfect_meteo", "dev_cv"),
               _row(b, "rf", "peak_bias_Q99", -40.0, -50.0, -30.0 if b != 195 else 5.0, "perfect_meteo", "dev_cv")]
    cv = []
    for b, (rf, p) in zip(basins, [(0.18, 0.15), (0.12, 0.17), (0.0, 0.06)]):
        cv += [{"basin_id": b, "model": "rf", "metric": "CSI_Q99", "value": rf},
               {"basin_id": b, "model": "persistence", "metric": "CSI_Q99", "value": p}]
    res = tmp_path / "cp4"
    res.mkdir()
    pd.DataFrame(ho).to_csv(res / "holdout_H7.csv", index=False)
    pd.DataFrame(ab).to_csv(res / "ablation_H7.csv", index=False)
    pd.DataFrame(cv).to_csv(tmp_path / "cv.csv", index=False)
    cfg = copy.deepcopy(CFG4)
    cfg["results_dir"] = str(res)
    cfg["pivot"]["D2"]["source"] = str(tmp_path / "cv.csv")
    out = {s["key"]: s for s in check(cfg)}
    assert out["D1"]["passed"] and out["D1"]["n_basins"] == 2      # 533 tie on CSI counts (>=), 332 fails
    assert out["D1_lstm"]["passed"] and out["D1_lstm"]["n_basins"] == 3
    assert not out["D2"]["passed"] and out["D2"]["n_basins"] == 1 and out["D2"]["holdout_agrees"]
    assert out["D3a"]["passed"] and out["D3a"]["n_basins"] == 3
    assert out["D3b"]["passed"] and out["D3b"]["n_basins"] == 2
    assert not out["D4"]["passed"]
