"""CP3 tests: representation C alignment, LSTM fold periods, agreement with NeuralHydrology's
own sample selection, and the CP3 evaluation helpers (run: `pytest -q`)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.features.build_features import load_yaml
from src.learning.common import DAY, in_periods, dev_target_range, lstm_folds, lstm_train_issue_dates
from src.learning.evaluate_cp3 import peak_bias, peak_group_stats
from src.learning.export_nh import build_nh_frame
from tests.test_cp2 import synthetic_basin

ROOT = Path(__file__).resolve().parents[1]
CFG3 = load_yaml(ROOT / "configs" / "cp3.yaml")
CFG2 = load_yaml(ROOT / CFG3["cp2_config"])
LEAD = int(CFG2["lead_days"])
SEQ = int(CFG3["lstm"]["seq_length"])
UPSTREAM = [11, 12]
DYN = CFG3["nh_data"]["dynamic_inputs"]
TGT = CFG3["nh_data"]["target"]


@pytest.fixture(scope="module")
def raw():
    return synthetic_basin(seed=5, with_nan=True)


@pytest.fixture(scope="module")
def nh(raw):
    return build_nh_frame(raw, UPSTREAM, CFG2, CFG3)


# ----------------------------------------------------------------------------- 1 alignment
def test_target_is_q_target_two_days_ahead(raw, nh):
    t0, t1 = dev_target_range(CFG2)
    target_date = nh.index + LEAD * DAY
    inside = (target_date >= t0) & (target_date <= t1)
    expected = raw["q_target"].reindex(target_date).to_numpy()
    np.testing.assert_array_equal(nh[TGT].to_numpy()[inside], expected[inside])
    assert nh[TGT].to_numpy()[~inside].size and np.isnan(nh[TGT].to_numpy()[~inside]).all()
    # no hold-out data in the export at all
    assert nh.index.max() == t1


def test_dynamic_inputs_are_same_day_values(raw, nh):
    r = raw.loc[nh.index]
    np.testing.assert_array_equal(nh["q_obs"].to_numpy(), r["q_target"].to_numpy())
    up = r[[f"q_up_{i}" for i in UPSTREAM]]
    np.testing.assert_array_equal(nh["q_up_sum"].to_numpy(), up.sum(axis=1, min_count=2).to_numpy())
    assert nh["q_up_sum"].isna().sum() == up.isna().any(axis=1).sum() > 0   # missing gauge -> NaN, not partial
    for v in DYN:
        if v in raw.columns:
            np.testing.assert_array_equal(nh[v].to_numpy(), r[v].to_numpy())


def test_inputs_do_not_see_the_future(raw, nh):
    rng = np.random.default_rng(1)
    for t in rng.choice(nh.index[400:-400], 5, replace=False):
        noisy = raw.copy()
        noisy.loc[noisy.index > t] = rng.normal(0, 100, (int((noisy.index > t).sum()), noisy.shape[1]))
        nh2 = build_nh_frame(noisy, UPSTREAM, CFG2, CFG3)
        pd.testing.assert_series_equal(nh.loc[t, DYN], nh2.loc[t, DYN])


# ----------------------------------------------------------------------------- 2 folds
def test_no_training_sample_touches_the_test_block(nh):
    purge = int(CFG2["folds"]["purge_days"])
    t0, t1 = dev_target_range(CFG2)
    folds = lstm_folds(CFG2, CFG3, nh.index.min())
    assert len(folds) == len(CFG2["folds"]["blocks"])
    for f in folds:
        t = lstm_train_issue_dates(nh, f, CFG3)
        assert len(t) > 0
        win_start, win_end, target = t - (SEQ - 1) * DAY, t, t + LEAD * DAY
        overlaps = (win_start <= f.last_day) & (win_end >= f.first_day)
        assert not overlaps.any(), f"fold {f.fold_id}: input window overlaps the test block"
        assert not ((target >= f.first_day) & (target <= f.last_day)).any()
        before = target < f.first_day
        assert (target[before] < f.first_day - purge * DAY).all(), "CP2 purge before the block not kept"
        assert ((target >= t0) & (target <= t1)).all() and (win_start >= nh.index.min()).all()
        assert f.test_period == (f.first_day - LEAD * DAY, f.last_day - LEAD * DAY)


# ----------------------------------------------------------------------------- 3 agreement with NH
def test_neuralhydrology_trains_on_exactly_these_days(nh, tmp_path):
    from neuralhydrology.datasetzoo.genericdataset import GenericDataset
    from neuralhydrology.utils.config import Config

    cfg3 = copy.deepcopy(CFG3)
    data = tmp_path / "nh"
    (data / "time_series").mkdir(parents=True)
    (data / "attributes").mkdir()
    frames = {"1": nh, "2": build_nh_frame(synthetic_basin(seed=6, with_nan=True), UPSTREAM, CFG2, CFG3)}
    for b, f in frames.items():
        xr.Dataset.from_dataframe(f).to_netcdf(data / "time_series" / f"{b}.nc")
    attrs = pd.DataFrame({a: [1.0 + i, 2.0 + 3 * i] for i, a in enumerate(cfg3["nh_data"]["static_attributes"])},
                         index=pd.Index(list(frames), name="gauge_id"))
    attrs.to_csv(data / "attributes" / "attributes.csv")
    (data / "basins.txt").write_text("\n".join(frames) + "\n")
    cfg3["nh_data"]["data_dir"] = str(data)
    fold = lstm_folds(CFG2, cfg3, nh.index.min())[2]          # a middle fold: two training slices
    assert len(fold.train_periods) == 2
    from src.learning.run_lstm import nh_config
    c = nh_config(cfg3, fold, 0, tmp_path / "run", epochs=1)
    c["train_dir"] = str(tmp_path / "train_data")
    (tmp_path / "train_data").mkdir()
    ds = GenericDataset(cfg=Config(c), is_train=True, period="train")
    for b, f in frames.items():
        nh_dates = sorted(pd.Timestamp(ds._dates[bb]["1D"][idx[0]]) for bb, idx in ds.lookup_table.values() if bb == b)
        ours = list(lstm_train_issue_dates(f, fold, cfg3))
        assert len(ours) > 0 and len(ours) < in_periods_count(f, fold)   # NaN windows were removed
        assert nh_dates == ours, f"basin {b}: NH {len(nh_dates)} samples vs ours {len(ours)}"


# ----------------------------------------------------------------------------- 4 evaluation helpers
def test_peak_bias():
    g = pd.DataFrame({"y_obs": [1.0, 10.0, 20.0, 5.0], "y_pred": [100.0, 5.0, 15.0, 0.0],
                      "thr_Q99": 8.0, "target_hy": [1990, 1990, 1991, 1991]})
    S = peak_group_stats(g, "Q99", [1990, 1991])
    assert S[:, 2].tolist() == [1, 1]
    assert peak_bias(S.sum(0)) == pytest.approx(100 * (20 - 30) / 30)


def test_paired_delta_is_zero_for_identical_models():
    from src.evaluation import metrics as M
    rng = np.random.default_rng(0)
    y = rng.gamma(2, 5, 3000)
    hy = np.repeat(np.arange(10), 300)
    p = y + rng.normal(0, 3, y.size)
    G, names = M.group_stats(y, p, {"Q95": np.quantile(y, 0.95)}, hy, list(range(10)))
    W = M.bootstrap_weights(10, 200, 0)
    d = M.bootstrap_metrics(G, names, ["Q95"], W)["NSE"] - M.bootstrap_metrics(G, names, ["Q95"], W)["NSE"]
    assert np.all(d == 0)


def in_periods_count(f: pd.DataFrame, fold) -> int:
    return int(in_periods(f.index, fold.train_periods).sum())
