"""CP3 shared helpers: configs, LSTM fold periods and the matched training days.

Date conventions
    issue date t   = the date a forecast is made (end of day t); NH's `date` coordinate
    target date    = t + lead_days; folds, thresholds and hydrological years use it (as in CP2)

LSTM folds (same blocks as CP2, test block = target dates [first_day, last_day]):
    before the block: training targets end `purge_days` before first_day (CP2 purge)
    after the block:  training issue dates start at last_day + gap_after_days, so the input
                      window [t - seq_length + 1, t] never contains a test-block day
    every training issue date needs seq_length days of record behind it
NH periods are given as issue dates; `lstm_train_issue_dates` reproduces which samples NH
keeps (window complete and without NaN, target not NaN), and the RF / baselines /
thresholds of CP3 are fitted on exactly those days.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.folds import fold_blocks
from src.features.build_features import hy_bounds, load_configs, load_yaml

DAY = pd.Timedelta(days=1)


def load_cp3(path: str | Path) -> tuple[dict, dict, dict]:
    """Return (cp3 config, cp2 config, basins config)."""
    cfg3 = load_yaml(path)
    cfg2, bcfg = load_configs(cfg3["cp2_config"])
    return cfg3, cfg2, bcfg


def dev_target_range(cfg2: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last development TARGET date (warm-up excluded)."""
    first, last = hy_bounds(*cfg2["development_hy"], int(cfg2["hydro_year_start_month"]))
    first = max(first, pd.Timestamp(cfg2["warmup"]["end"]) + DAY)
    return first, last


@dataclass
class LstmFold:
    fold_id: int
    test_hy: tuple[int, int]
    first_day: pd.Timestamp                       # test block, target dates
    last_day: pd.Timestamp
    train_periods: list[tuple[pd.Timestamp, pd.Timestamp]]   # issue dates, inclusive
    test_period: tuple[pd.Timestamp, pd.Timestamp]           # issue dates, inclusive


def lstm_folds(cfg2: dict, cfg3: dict, data_start: pd.Timestamp) -> list[LstmFold]:
    lead = int(cfg2["lead_days"])
    seq = int(cfg3["lstm"]["seq_length"])
    purge = int(cfg2["folds"]["purge_days"])
    gap = int(cfg3["lstm_folds"]["gap_after_days"])
    if gap < seq:
        raise ValueError(f"gap_after_days ({gap}) < seq_length ({seq}): input windows would see the test block")
    sm = int(cfg2["hydro_year_start_month"])
    t0, t1 = dev_target_range(cfg2)
    earliest = max(t0 - lead * DAY, pd.Timestamp(data_start) + (seq - 1) * DAY)
    latest = t1 - lead * DAY
    out = []
    for k, (a, b) in enumerate(fold_blocks(cfg2, "blocked")):
        first, last = hy_bounds(a, b, sm)
        periods = []
        before_end = first - (purge + 1 + lead) * DAY      # target = first - purge - 1
        if before_end >= earliest:
            periods.append((earliest, before_end))
        after_start = max(last + gap * DAY, earliest)
        if after_start <= latest:
            periods.append((after_start, latest))
        out.append(LstmFold(k, (a, b), first, last, periods,
                            (first - lead * DAY, last - lead * DAY)))
    return out


def in_periods(dates, periods) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    m = np.zeros(len(d), bool)
    for s, e in periods:
        m |= np.asarray((d >= s) & (d <= e))
    return m


def valid_windows(nh_df: pd.DataFrame, inputs: list[str], seq: int) -> np.ndarray:
    """True at t if all `inputs` are present on every day t-seq+1 .. t (daily index required)."""
    if len(nh_df) > 1 and not (np.diff(nh_df.index.values) == np.timedelta64(1, "D")).all():
        raise ValueError("NH frame must have a gap-free daily index")
    ok = nh_df[inputs].notna().all(axis=1).astype(float)
    return (ok.rolling(seq, min_periods=seq).min() == 1).to_numpy()


def lstm_train_issue_dates(nh_df: pd.DataFrame, fold: LstmFold, cfg3: dict) -> pd.DatetimeIndex:
    """Issue dates NH trains on for this fold and basin (same rules as NH's sample validation)."""
    nd = cfg3["nh_data"]
    keep = (in_periods(nh_df.index, fold.train_periods)
            & valid_windows(nh_df, nd["dynamic_inputs"], int(cfg3["lstm"]["seq_length"]))
            & nh_df[nd["target"]].notna().to_numpy())
    return nh_df.index[keep]


def fmt_date(d) -> str:
    """NH config date format."""
    return pd.Timestamp(d).strftime("%d/%m/%Y")
