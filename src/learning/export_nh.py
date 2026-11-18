"""CP3 representation C: export the processed basin tables for NeuralHydrology (GenericDataset).

Writes (outside git, under nh_data.data_dir):
    time_series/<basin_id>.nc    coordinate `date` = issue date t; dynamic inputs of day t and
                                 the target q_t2 = q_target(t + lead) [m3/s]
    attributes/attributes.csv    static physiographic attributes (LamaH-CE), index gauge_id
    basins.txt                   one basin id per line
    manifest.json                date range, NaN counts, attribute values

Causality: every dynamic input is the value of day t itself (no shift). The target is looked
up by date (t + lead), never by shifting the inputs. Only development target dates are kept
(q_t2 is NaN for warm-up targets) and the files end on the last development day, so hold-out
data is not in the export at all.

Usage:
    python -m src.learning.export_nh --config configs/cp3.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.features.build_features import load_basin_table
from src.learning.common import DAY, dev_target_range, load_cp3


def build_nh_frame(df: pd.DataFrame, upstream: list[int], cfg2: dict, cfg3: dict) -> pd.DataFrame:
    """Daily NH table of one basin, indexed by issue date t (named `date`)."""
    nd = cfg3["nh_data"]
    lead = int(cfg2["lead_days"])
    t0, t1 = dev_target_range(cfg2)
    up_cols = [f"q_up_{i}" for i in upstream]
    missing = [c for c in up_cols if c not in df.columns]
    if not upstream or missing:
        raise ValueError(f"upstream gauges missing in the processed table: {missing or 'none listed'}")
    derived = {
        "q_obs": df["q_target"],
        # NaN if any upstream gauge is missing that day (no silent partial sums)
        "q_up_sum": df[up_cols].sum(axis=1, min_count=len(up_cols)),
    }
    out = pd.DataFrame(index=df.index)
    for v in nd["dynamic_inputs"]:
        if v in derived:
            out[v] = derived[v]
        elif v in df.columns:
            out[v] = df[v]
        else:
            raise KeyError(f"dynamic input {v!r} is neither derived nor a processed column")
    target_date = df.index + lead * DAY
    y = df["q_target"].reindex(target_date).to_numpy().copy()
    y[(target_date < t0) | (target_date > t1)] = np.nan
    out[nd["target"]] = y
    out = out.loc[:t1]
    out.index.name = "date"
    return out


def read_attributes(lamah_root: str | Path, cfg3: dict, basin_ids: list[int]) -> pd.DataFrame:
    nd = cfg3["nh_data"]
    path = Path(lamah_root) / nd["attributes_file"]
    a = pd.read_csv(path, sep=";")
    cols = list(nd["static_attributes"])
    missing = [c for c in cols if c not in a.columns]
    if missing:
        raise KeyError(f"{path}: columns not found: {missing}")
    a = a.set_index("ID").reindex(basin_ids)[cols]
    if a.isna().any().any():
        raise ValueError(f"static attributes missing for some basins:\n{a}")
    a.index = [str(i) for i in basin_ids]
    a.index.name = "gauge_id"
    return a


def export(cfg3: dict, cfg2: dict, bcfg: dict) -> dict:
    out_dir = Path(cfg3["nh_data"]["data_dir"])
    (out_dir / "time_series").mkdir(parents=True, exist_ok=True)
    (out_dir / "attributes").mkdir(parents=True, exist_ok=True)
    manifest = {"basins": {}}
    ids = [b["id"] for b in bcfg["basins"]]
    for b in bcfg["basins"]:
        df = load_basin_table(cfg2["processed_dir"], b["id"])
        nh = build_nh_frame(df, b["upstream"], cfg2, cfg3)
        path = out_dir / "time_series" / f"{b['id']}.nc"
        xr.Dataset.from_dataframe(nh).to_netcdf(path)
        tgt = cfg3["nh_data"]["target"]
        manifest["basins"][str(b["id"])] = {
            "first_date": str(nh.index.min().date()), "last_date": str(nh.index.max().date()),
            "n_days": len(nh), "n_valid_target": int(nh[tgt].notna().sum()),
            "n_nan": {c: int(v) for c, v in nh.isna().sum().items()},
            "upstream": b["upstream"]}
        print(f"  basin {b['id']}: {len(nh)} days {nh.index.min().date()} .. {nh.index.max().date()}, "
              f"{manifest['basins'][str(b['id'])]['n_valid_target']} valid targets -> {path}")
    attrs = read_attributes(bcfg["lamah_root"], cfg3, ids)
    attrs.to_csv(out_dir / "attributes" / "attributes.csv")
    (out_dir / "basins.txt").write_text("\n".join(str(i) for i in ids) + "\n", encoding="utf-8")
    manifest["static_attributes"] = attrs.reset_index().to_dict(orient="records")
    manifest["dynamic_inputs"] = cfg3["nh_data"]["dynamic_inputs"]
    manifest["target"] = cfg3["nh_data"]["target"]
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  static attributes:\n{attrs.to_string()}")
    return manifest


def load_nh_frame(cfg3: dict, basin_id) -> pd.DataFrame:
    path = Path(cfg3["nh_data"]["data_dir"]) / "time_series" / f"{basin_id}.nc"
    with xr.open_dataset(path) as ds:
        return ds.to_dataframe().sort_index()


def main() -> None:
    ap = argparse.ArgumentParser(description="CP3: export representation C for NeuralHydrology")
    ap.add_argument("--config", default="configs/cp3.yaml")
    args = ap.parse_args()
    t = time.perf_counter()
    cfg3, cfg2, bcfg = load_cp3(args.config)
    print(f"Exporting NH GenericDataset to {cfg3['nh_data']['data_dir']}/")
    export(cfg3, cfg2, bcfg)
    print(f"Done in {time.perf_counter() - t:.1f} s.")


if __name__ == "__main__":
    main()
