"""Smoke test: build a small fake LamaH-CE folder and run the full CP1 pipeline on it,
then the CP2 pipeline (features, folds, baselines, metrics, figures) on its output, then
the CP3 pipeline (NH export, a tiny LSTM on every fold, matched evaluation), then the CP4
pipeline (zone basin + hold-out export, tiny hold-out LSTM, ablation, hold-out / zone / event
evaluation, pivot check).

It checks that your Python environment works before you point the config at the
real data. The fake files imitate the documented format (semicolon separator,
-999 gap code, ckhs/qceq/qcol flags); the real files are validated separately by
`python -m src.data.inspect_files`.

Usage:
    python -m tests.smoke_test
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

BASINS = {533: [530, 532], 332: [328, 331], 195: [193, 194]}
ZONE = {569: [567, 568]}          # CP4 unseen-zone basin (reserve basin of configs/basins.yaml)
METEO = ["prec", "2m_temp_mean", "2m_temp_min", "2m_temp_max", "swe", "volsw_123"]


def _calendar(start="1981-01-01", end="2017-12-31") -> pd.DataFrame:
    d = pd.date_range(start, end, freq="D")
    return pd.DataFrame({"YYYY": d.year, "MM": d.month, "DD": d.day}), d


def make_fake_lamah(root: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    cal, d = _calendar()
    doy = d.dayofyear.to_numpy()
    run_dir = root / "D_gauges" / "2_timeseries" / "daily"
    met_dir = root / "A_basins_total_upstrm" / "2_timeseries" / "daily"
    run_dir.mkdir(parents=True)
    met_dir.mkdir(parents=True)

    ids = sorted({i for b, ups in {**BASINS, **ZONE}.items() for i in [b, *ups]})
    for gid in ids:
        base = 10 + 8 * np.sin(2 * np.pi * (doy - 90) / 365.25)
        spikes = rng.gamma(0.3, 15, len(d))
        q = np.round(np.convolve(base + spikes, np.ones(3) / 3, mode="same"), 3)
        q[np.arange(40) * 100 + 7] = -999          # 40 isolated one-day gaps
        q[5000:5012] = -999                              # one 12-day gap
        df = cal.copy()
        df["qobs"] = q
        df["ckhs"], df["qceq"], df["qcol"] = 1, 0, 0
        df.to_csv(run_dir / f"ID_{gid}.csv", sep=";", index=False)

    for bid in {**BASINS, **ZONE}:
        df = cal.copy()
        df["DOY"] = doy
        df["prec"] = np.round(rng.gamma(0.6, 5, len(d)), 2)
        t = 8 + 10 * np.sin(2 * np.pi * (doy - 110) / 365.25)
        df["2m_temp_mean"], df["2m_temp_min"], df["2m_temp_max"] = t, t - 5, t + 5
        df["swe"] = np.clip(-t, 0, None) * 10
        df["volsw_123"] = np.round(0.3 + 0.05 * np.sin(2 * np.pi * doy / 365.25), 3)   # NH needs std > 0
        df.to_csv(met_dir / f"ID_{bid}.csv", sep=";", index=False)

    attr = root / "D_gauges" / "1_attributes"
    attr.mkdir(parents=True)
    pd.DataFrame({"ID": ids, "river": "fake", "area_gov": [500 if i in BASINS else 150 for i in ids],
                  "degimpact": "l"}).to_csv(attr / "Gauge_attributes.csv", sep=";", index=False)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_fake_lamah(tmp / "LamaH-CE")
        cfg = yaml.safe_load(open("configs/basins.yaml", encoding="utf-8"))
        cfg["lamah_root"] = str(tmp / "LamaH-CE")
        cfg["output"] = {"processed_dir": str(tmp / "processed"), "results_dir": str(tmp / "results")}
        cfg_path = tmp / "cfg.yaml"
        yaml.safe_dump(cfg, open(cfg_path, "w", encoding="utf-8"))
        r = subprocess.run([sys.executable, "-m", "src.data.build_dataset", "--config", str(cfg_path)],
                           capture_output=True, text=True)
        print(r.stdout[-1500:])
        if r.returncode != 0:
            print(r.stderr)
            raise SystemExit("SMOKE TEST FAILED")
        res = tmp / "results"
        expected = ["basin_summary.csv", "gap_report.csv", "events_Q99.csv",
                    "fig_cp1_record_overview.png", "fig_cp1_regimes.png"]
        missing = [f for f in expected if not (res / f).exists()]
        if missing:
            raise SystemExit(f"SMOKE TEST FAILED, missing outputs: {missing}")
        gaps = pd.read_csv(res / "gap_report.csv")
        tgt = gaps[(gaps.series == "q_target")]
        assert (tgt.n_missing == 52).all(), tgt  # 40 isolated + 12 consecutive
        assert (tgt.longest_gap_days == 12).all(), tgt
        print("CP1 smoke OK")
        smoke_cp2(tmp, cfg_path)
        smoke_cp3(tmp)
        smoke_cp4(tmp)
        print("SMOKE TEST OK")


def smoke_cp2(tmp: Path, basins_cfg_path: Path) -> None:
    """Run the CP2 entry point on the fake processed tables (small RF to stay fast)."""
    cfg = yaml.safe_load(open("configs/cp2.yaml", encoding="utf-8"))
    cfg["basins_config"] = str(basins_cfg_path)
    cfg["processed_dir"] = str(tmp / "processed")
    cfg["results_dir"] = str(tmp / "results_cp2")
    cfg["baselines"]["random_forest"]["n_estimators"] = 10
    cfg["metrics"]["bootstrap"]["n_resamples"] = 100
    cfg_path = tmp / "cfg_cp2.yaml"
    yaml.safe_dump(cfg, open(cfg_path, "w", encoding="utf-8"), sort_keys=False)
    for extra in ([], ["--folds", "loyo"]):
        r = subprocess.run([sys.executable, "-m", "src.baselines.run_cp2", "--config", str(cfg_path), *extra],
                           capture_output=True, text=True)
        print(r.stdout[-1200:])
        if r.returncode != 0:
            print(r.stderr[-3000:])
            raise SystemExit("SMOKE TEST FAILED (CP2)")
    res = tmp / "results_cp2"
    expected = ["folds.csv", "predictions.csv.gz", "metrics_by_fold.csv", "table_cp2_main.csv",
                "table_cp2_main.md", "run_info.json", "SUMMARY.md", "fig_cp2_protocol.png",
                "fig_cp2_protocol.pdf", "fig_cp2_skill.png", "fig_cp2_skill.pdf", "table_cp2_loyo.csv"]
    missing = [f for f in expected if not (res / f).exists()]
    if missing:
        raise SystemExit(f"SMOKE TEST FAILED, missing CP2 outputs: {missing}")
    tab = pd.read_csv(res / "table_cp2_main.csv")
    assert len(tab) == 3 * 4, tab[["basin_id", "label"]]          # 3 basins x (2 baselines + 2 RF)
    info = json.load(open(res / "run_info.json", encoding="utf-8"))
    assert isinstance(info["git_dirty"], bool) or info["git_dirty"] is None, info.get("git_dirty")
    assert (res / "metrics_pooled.csv").exists()
    dropped = [v["n_dropped_nan_dev"] for v in info["samples_per_basin"].values()]
    assert all(d > 0 for d in dropped), dropped                   # fake data has NaN target days
    print("CP2 smoke OK")


def smoke_cp3(tmp: Path) -> None:
    """CP3 on the fake data: export, a tiny LSTM (seq 30, hidden 4, 1 epoch, 2 seeds) on all
    6 folds, then the evaluation. Checks the chain, not the skill."""
    cfg3 = yaml.safe_load(open("configs/cp3.yaml", encoding="utf-8"))
    attr_dir = tmp / "LamaH-CE" / "A_basins_total_upstrm" / "1_attributes"
    attr_dir.mkdir(parents=True, exist_ok=True)
    cols = cfg3["nh_data"]["static_attributes"]
    ids = [*BASINS, *ZONE]
    pd.DataFrame({"ID": ids, **{c: [1.0 + i + 2 * j for j in range(len(ids))] for i, c in enumerate(cols)}}
                 ).to_csv(attr_dir / "Catchment_attributes.csv", sep=";", index=False)
    cfg3["cp2_config"] = str(tmp / "cfg_cp2.yaml")
    cfg3["results_dir"] = str(tmp / "results_cp3")
    cfg3["nh_data"]["data_dir"] = str(tmp / "nh")
    cfg3["lstm"].update({"seq_length": 30, "hidden_size": 4, "epochs": 1, "batch_size": 512, "seeds": [0, 1],
                         "runs_dir": str(tmp / "nh_runs")})
    cfg3["lstm_folds"]["gap_after_days"] = 32
    cfg3["matched_rf"]["seeds"] = [0]
    cfg_path = tmp / "cfg_cp3.yaml"
    yaml.safe_dump(cfg3, open(cfg_path, "w", encoding="utf-8"), sort_keys=False)
    for mod, extra in [("src.learning.export_nh", []), ("src.learning.run_lstm", ["--allow-dirty"]),
                       ("src.learning.run_lstm", ["--status"]), ("src.learning.evaluate_cp3", [])]:
        r = subprocess.run([sys.executable, "-m", mod, "--config", str(cfg_path), *extra],
                           capture_output=True, text=True)
        print(r.stdout[-800:])
        if r.returncode != 0:
            print(r.stderr[-6000:])
            raise SystemExit(f"SMOKE TEST FAILED (CP3: {mod})")
    res = tmp / "results_cp3"
    expected = ["results_v1_H7.csv", "table_main.md", "run_info.json", "folds_cp3.csv", "fig_delta.png"]
    missing = [f for f in expected if not (res / f).exists()]
    if missing:
        raise SystemExit(f"SMOKE TEST FAILED, missing CP3 outputs: {missing}")
    assert len(list((res / "preds").glob("lstm_f*_s*.csv"))) == 6 * 2
    t = pd.read_csv(res / "results_v1_H7.csv")
    assert set(t.model) == {"persistence", "climatology", "rf", "lstm", "lstm_minus_rf"}, set(t.model)
    assert len(t) == 3 * (4 * 10 + 3), len(t)
    assert t.loc[t.model == "lstm", "n_seeds"].eq(2).all()
    info = json.load(open(res / "run_info.json", encoding="utf-8"))
    assert len(info["lstm_runs"]) == 12 and all(v > 0 for v in info["test_days_dropped"].values())
    print("CP3 smoke OK")


def smoke_cp4(tmp: Path) -> None:
    """CP4 on the fake data: zone table + hold-out export, a tiny hold-out LSTM (2 seeds), the
    ablation (must reproduce the CP3 smoke RF), hold-out / zone / event evaluation, pivot check."""
    cfg4 = yaml.safe_load(open("configs/cp4.yaml", encoding="utf-8"))
    cfg4["cp3_config"] = str(tmp / "cfg_cp3.yaml")
    cfg4["results_dir"] = str(tmp / "results_cp4")
    cfg4["ablation"].update({"cp3_results": str(tmp / "results_cp3" / "results_v1_H7.csv"),
                             "cp3_preds_dir": str(tmp / "results_cp3" / "preds"), "seeds": [0]})
    cfg4["holdout"].update({"nh_data_dir": str(tmp / "nh_holdout"), "runs_dir": str(tmp / "nh_runs_holdout"),
                            "seeds": [0, 1]})
    cfg4["pivot"]["D2"]["source"] = cfg4["ablation"]["cp3_results"]
    cfg_path = tmp / "cfg_cp4.yaml"
    yaml.safe_dump(cfg4, open(cfg_path, "w", encoding="utf-8"), sort_keys=False)
    for mod, extra in [("src.prediction.export_holdout", []),
                       ("src.prediction.run_holdout_lstm", ["--allow-dirty", "--max-runs", "1"]),
                       ("src.prediction.run_holdout_lstm", ["--allow-dirty"]),
                       ("src.prediction.run_holdout_lstm", ["--status"]),
                       ("src.prediction.ablation", []),
                       ("src.prediction.evaluate_holdout", []),
                       ("src.evaluation.pivot_check", [])]:
        r = subprocess.run([sys.executable, "-m", mod, "--config", str(cfg_path), *extra],
                           capture_output=True, text=True)
        print(r.stdout[-900:])
        if r.returncode != 0:
            print(r.stderr[-6000:])
            raise SystemExit(f"SMOKE TEST FAILED (CP4: {mod})")
    res = tmp / "results_cp4"
    expected = ["ablation_H7.csv", "ablation_columns.csv", "table_ablation.md", "fig_ablation.png",
                "fig_ablation.pdf", "holdout_H7.csv", "table_holdout.md", "table_events.md", "fig_events.png",
                "fig_events.pdf", "pivot_check.md", "pivot_check.json", "run_info.json", "zone_gap_report.csv",
                "zone_attributes.csv", "preds/lstm_holdout_s0.csv", "preds/lstm_holdout_s1.csv"]
    missing = [f for f in expected if not (res / f).exists()]
    if missing:
        raise SystemExit(f"SMOKE TEST FAILED, missing CP4 outputs: {missing}")
    ab = pd.read_csv(res / "ablation_H7.csv")
    assert set(ab.variant) == set(cfg4["ablation"]["variants"]), set(ab.variant)
    assert (ab.split == "dev_cv").all()
    ho = pd.read_csv(res / "holdout_H7.csv")
    assert set(ho.split) == {"holdout", "holdout_zone"}
    assert set(ho[ho.split == "holdout_zone"].basin_id) == set(ZONE)
    assert set(ho[ho.split == "holdout"].model) == {"persistence", "climatology", "rf", "lstm",
                                                    "lstm_minus_rf", "rf_minus_persistence"}
    assert set(ho[ho.split == "holdout_zone"].model) == {"persistence", "climatology", "rf_local", "lstm",
                                                         "lstm_minus_persistence", "lstm_minus_rf_local"}
    info = json.load(open(res / "run_info.json", encoding="utf-8"))
    assert {"ablation", "holdout"} <= set(info) and info["ablation"]["cp3_check_numbers"] > 0
    assert all(r["attribute_scaler_from_training_basins_only"] for r in info["holdout"]["lstm_runs"])
    for b, st in info["holdout"]["per_basin"].items():
        assert st["train_target_range"][1] <= "2010-09-30", (b, st["train_target_range"])
    print("CP4 smoke OK")


if __name__ == "__main__":
    main()
