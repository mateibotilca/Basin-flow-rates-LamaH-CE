"""CP4 Steps 4-5 (data): zone basin table + NeuralHydrology export with the hold-out targets.

1. Zone basin (configs/cp4.yaml `zone`, reserve basin of configs/basins.yaml): its processed
   table is built with the CP1 code (src.data.build_dataset.build_basin) into
   `<processed_dir>/basin_<id>.csv`; the CP1 gap report of the zone goes to
   `<results_dir>/zone_gap_report.csv`. configs/basins.yaml is not changed.
2. NH export to `holdout.nh_data_dir` (outside git; the CP3 export is not touched): same
   representation C as CP3 (src.learning.export_nh.build_nh_frame), but the target q_t2 is
   kept for development AND hold-out target dates (HY1982-2017). Training never reads the
   hold-out targets: the NH training period ends at the last development target - lead.
   basins.txt      = training basins (the 3 CP3 basins)
   basins_test.txt = training basins + zone basin (zone only in the test basin file)

Usage:
    python -m src.prediction.export_holdout --config configs/cp4.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import xarray as xr

from src.data.build_dataset import build_basin, gap_report
from src.features.build_features import load_basin_table
from src.learning.export_nh import build_nh_frame, read_attributes
from src.prediction.common import basin_info, cfg_with_target_range, load_cp4

TEST_BASIN_FILE = "basins_test.txt"


def basin_lists(bcfg: dict, cfg4: dict) -> tuple[list[int], list[int]]:
    train = [int(b["id"]) for b in bcfg["basins"]]
    zone = int(cfg4["zone"]["id"])
    if zone in train:
        raise ValueError(f"zone basin {zone} is a training basin")
    return train, train + [zone]


def build_zone_table(cfg4: dict, cfg2: dict, bcfg: dict, res: Path) -> pd.DataFrame:
    z = cfg4["zone"]
    entry = {"id": int(z["id"]), "name": z["name"], "regime": z["regime"], "upstream": list(z["upstream"])}
    start, end = bcfg["period"]["start"], bcfg["period"]["end"]
    df = build_basin(bcfg["lamah_root"], entry, bcfg["meteo_vars"], start, end)
    gaps = gap_report(df, entry["id"])
    res.mkdir(parents=True, exist_ok=True)
    gaps.to_csv(res / "zone_gap_report.csv", index=False)
    full_gap = gaps[gaps.n_missing == gaps.n_days]
    if len(full_gap):
        raise SystemExit(f"zone basin {entry['id']}: series without any data {list(full_gap.series)} - stop and ask")
    out = Path(cfg2["processed_dir"]) / f"basin_{entry['id']}.csv"
    df.to_csv(out, float_format="%.4f")          # same format as CP1
    print(f"  zone basin {entry['id']} ({entry['name']}): {len(df)} days -> {out}")
    print(gaps[["series", "n_missing", "longest_gap_days"]].to_string(index=False))
    return gaps


def export(cfg4: dict, cfg3: dict, cfg2: dict, bcfg: dict) -> dict:
    out_dir = Path(cfg4["holdout"]["nh_data_dir"])
    (out_dir / "time_series").mkdir(parents=True, exist_ok=True)
    (out_dir / "attributes").mkdir(parents=True, exist_ok=True)
    cfg_t = cfg_with_target_range(cfg2, cfg2["development_hy"][0], cfg2["holdout_hy"][1])
    info = basin_info(bcfg, cfg4)
    train, test = basin_lists(bcfg, cfg4)
    tgt = cfg3["nh_data"]["target"]
    manifest = {"train_basins": train, "test_basins": test, "basins": {}}
    for bid in test:
        df = load_basin_table(cfg2["processed_dir"], bid)
        nh = build_nh_frame(df, info[bid]["upstream"], cfg_t, cfg3)
        path = out_dir / "time_series" / f"{bid}.nc"
        xr.Dataset.from_dataframe(nh).to_netcdf(path)
        manifest["basins"][str(bid)] = {
            "first_date": str(nh.index.min().date()), "last_date": str(nh.index.max().date()),
            "n_days": len(nh), "n_valid_target": int(nh[tgt].notna().sum()),
            "n_nan": {c: int(v) for c, v in nh.isna().sum().items()}, "upstream": info[bid]["upstream"],
            "role": "train+test" if bid in train else "test only (unseen zone)"}
        print(f"  basin {bid}: {len(nh)} days {nh.index.min().date()} .. {nh.index.max().date()} -> {path}")
    attrs = read_attributes(bcfg["lamah_root"], cfg3, test)
    attrs.to_csv(out_dir / "attributes" / "attributes.csv")
    (out_dir / "basins.txt").write_text("\n".join(map(str, train)) + "\n", encoding="utf-8")
    (out_dir / TEST_BASIN_FILE).write_text("\n".join(map(str, test)) + "\n", encoding="utf-8")
    manifest["static_attributes"] = attrs.reset_index().to_dict(orient="records")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  static attributes:\n{attrs.to_string()}")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="CP4: zone basin table + NH export with hold-out targets")
    ap.add_argument("--config", default="configs/cp4.yaml")
    args = ap.parse_args()
    t = time.perf_counter()
    cfg4, cfg3, cfg2, bcfg = load_cp4(args.config)
    res = Path(cfg4["results_dir"])
    print("[1/2] zone basin processed table (CP1 code)")
    build_zone_table(cfg4, cfg2, bcfg, res)
    print(f"[2/2] NH export to {cfg4['holdout']['nh_data_dir']}/")
    export(cfg4, cfg3, cfg2, bcfg)
    print(f"Done in {time.perf_counter() - t:.1f} s.")


if __name__ == "__main__":
    main()
