"""CP4 Step 7: pre-registered pivot / continue check.

Reads the criteria from configs/cp4.yaml (`pivot`, committed before the hold-out run) and the
numbers from the result CSVs only:
    D1, D1_lstm, D4  -> results/cp4/holdout_H7.csv
    D2               -> results/cp3/results_v1_H7.csv (dev folds), hold-out reported next to it
    D3a, D3b         -> results/cp4/ablation_H7.csv
point = mean over seeds (full precision, no rounding); "CI excludes 0" uses the 90 % interval.
Writes results/cp4/pivot_check.md and pivot_check.json.

Usage:
    python -m src.evaluation.pivot_check --config configs/cp4.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.build_features import load_yaml

OPS = {"gt": (lambda a, b: a > b, ">"), "ge": (lambda a, b: a >= b, ">=")}


def _get(t: pd.DataFrame, basin: int, model: str, metric: str, variant: str | None = None) -> pd.Series:
    sel = (t.basin_id == basin) & (t.model == model) & (t.metric == metric)
    if variant is not None and "variant" in t:
        sel &= t.variant == variant
    r = t[sel]
    if len(r) != 1:
        raise KeyError(f"expected one row for basin {basin} model {model} metric {metric} variant {variant}, got {len(r)}")
    return r.iloc[0]


def compare_rule(t: pd.DataFrame, basins: list[int], conds: list[dict]) -> tuple[list[bool], list[str]]:
    """All conditions in the same basin; point values."""
    ok, lines = [], []
    for b in basins:
        parts, res = [], True
        for c in conds:
            a = float(_get(t, b, c["a"], c["metric"]).value)
            v = float(_get(t, b, c["b"], c["metric"]).value)
            f, sym = OPS[c["op"]]
            hit = bool(np.isfinite(a) and np.isfinite(v) and f(a, v))
            res &= hit
            parts.append(f"{c['metric']}: {c['a']} {a:.3f} {sym} {c['b']} {v:.3f} -> {'yes' if hit else 'no'}")
        ok.append(res)
        lines.append(f"| {b} | " + "; ".join(parts) + f" | {'yes' if res else 'no'} |")
    return ok, lines


def ci_rule(t: pd.DataFrame, basins: list[int], model: str, items: list[tuple[str, str]],
            variant: str | None = None) -> tuple[list[bool], list[str]]:
    """Any of (metric, direction) with the 90 % CI excluding 0 in that direction."""
    ok, lines = [], []
    for b in basins:
        parts, res = [], False
        for metric, direction in items:
            r = _get(t, b, model, metric, variant)
            lo, hi = float(r.ci90_low), float(r.ci90_high)
            hit = bool(lo > 0) if direction == "positive" else bool(hi < 0)
            res |= hit
            parts.append(f"Δ {metric} {float(r.value):+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'yes' if hit else 'no'}")
        ok.append(res)
        lines.append(f"| {b} | " + "; ".join(parts) + f" | {'yes' if res else 'no'} |")
    return ok, lines


def section(key: str, crit: dict, ok: list[bool], lines: list[str], need: int, extra: list[str] | None = None) -> dict:
    passed = sum(ok) >= need
    md = [f"## {key} - {crit['title']}: **{'PASS' if passed else 'FAIL'}** ({sum(ok)} of {len(ok)} basins, "
          f"need >= {need})", "", "| Basin | Numbers used | Condition met |", "|---|---|---|", *lines, "",
          f"**Action:** {crit['pass'] if passed else crit['fail']}", ""]
    if crit.get("note"):
        md.insert(-1, f"*Note:* {crit['note']}")
        md.insert(-1, "")
    if extra:
        md[-1:-1] = extra
    return {"key": key, "passed": passed, "n_basins": int(sum(ok)), "action": crit["pass"] if passed else crit["fail"],
            "md": md}


def check(cfg4: dict) -> list[dict]:
    p = cfg4["pivot"]
    need, basins = int(p["min_basins"]), [int(b) for b in p["basins"]]
    res = Path(cfg4["results_dir"])
    ho = pd.read_csv(res / "holdout_H7.csv")
    ab = pd.read_csv(res / "ablation_H7.csv")
    cv = pd.read_csv(p["D2"]["source"])
    out = []

    ok, lines = compare_rule(ho[ho.split == "holdout"], basins, p["D1"]["all_of"])
    out.append(section("D1", p["D1"], ok, lines, need))

    c = p["D1_lstm"]
    ok, lines = ci_rule(ho[ho.split == "holdout"], basins, c["delta_model"], [(m, "positive") for m in c["any_of_deltas"]])
    out.append(section("D1_lstm", c, ok, lines, need))

    c = p["D2"]
    ok, lines = compare_rule(cv, basins, [c["condition"]])
    ok_h, lines_h = compare_rule(ho[ho.split == "holdout"], basins, [c["condition"]])
    agree = (sum(ok) >= need) == (sum(ok_h) >= need)
    extra = ["Hold-out (reported, does not change the decision):", "",
             "| Basin | Numbers used | Condition met |", "|---|---|---|", *lines_h, "",
             f"Hold-out {'agrees' if agree else '**disagrees**'} with the dev-fold decision "
             f"({sum(ok_h)} of {len(ok_h)} basins on the hold-out).", ""]
    s = section("D2", c, ok, lines, need, extra)
    s["holdout_agrees"] = agree
    out.append(s)

    c = p["D3a"]
    ok, lines = ci_rule(ab, basins, "delta_vs_full", [(x["metric"], x["direction"]) for x in c["any_of"]], c["variant"])
    out.append(section("D3a", c, ok, lines, need))

    c = p["D3b"]
    ok, lines = [], []
    for b in basins:
        r = _get(ab, b, "rf", c["condition"]["metric"], c["variant"])
        hit = bool(float(r.ci90_high) < float(c["condition"]["ci_high_below"]))
        ok.append(hit)
        lines.append(f"| {b} | peak bias with {c['variant']} {float(r.value):+.1f} % "
                     f"[{float(r.ci90_low):+.1f}, {float(r.ci90_high):+.1f}] -> {'yes' if hit else 'no'} "
                     f"| {'yes' if hit else 'no'} |")
    out.append(section("D3b", c, ok, lines, need))

    c = p["D4"]
    zone = ho[ho.split == "holdout_zone"]
    ok, lines = compare_rule(zone, [int(c["basin"])], c["all_of"])
    out.append(section("D4", c, ok, lines, 1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="CP4: pre-registered pivot / continue check")
    ap.add_argument("--config", default="configs/cp4.yaml")
    args = ap.parse_args()
    cfg4 = load_yaml(args.config)
    res = Path(cfg4["results_dir"])
    out = check(cfg4)
    md = ["# CP4 pivot / continue check (pre-registered in configs/cp4.yaml)", "",
          "Criteria committed before the hold-out run. Point = mean over seeds (full precision); "
          "intervals = 90 % bootstrap over hydrological years. Numbers read from results/cp4/holdout_H7.csv, "
          "results/cp4/ablation_H7.csv and results/cp3/results_v1_H7.csv.", "",
          "| Criterion | Result | Action |", "|---|---|---|"]
    md += [f"| {s['key']} | {'PASS' if s['passed'] else 'FAIL'} | {s['action']} |" for s in out]
    md.append("")
    for s in out:
        md += s["md"]
    (res / "pivot_check.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (res / "pivot_check.json").write_text(json.dumps([{k: v for k, v in s.items() if k != "md"} for s in out],
                                                     indent=2), encoding="utf-8")
    for s in out:
        print(f"  {s['key']}: {'PASS' if s['passed'] else 'FAIL'} ({s['n_basins']} basins) -> {s['action']}")
    print(f"Written {res / 'pivot_check.md'}")


if __name__ == "__main__":
    main()
