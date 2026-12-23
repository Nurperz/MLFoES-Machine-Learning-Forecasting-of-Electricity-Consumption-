"""Test the improved method, unchanged, on more university buildings.

Run:  python more_buildings.py --data-dir building-data-genome-project-2/data
Run it after improved_model.py, because it reads the settings chosen there.

Same selection rule as campus_experiment.py, but up to five buildings per site instead of one:
the ones whose floor area is closest to the case building. The settings are the ones tuned on the
case building in 2016. Nothing is tuned again. The UCL calendar is used only at the UCL site (Robin).
Closing dates of the other universities are not in the dataset, so there only weekends count as days off.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker process; must be set before sklearn loads

import pandas as pd

import forecasting_experiments as fe
import improved_model as im

PER_SITE = 5


def choose_buildings(meta: pd.DataFrame, meters: pd.DataFrame) -> pd.DataFrame:
    pool = meta[meta.primaryspaceusage.eq("Education")
                & meta.sub_primaryspaceusage.isin(["College Laboratory", "College Classroom"])
                & meta.building_id.isin(meters.columns)].copy()
    y = meters[pool.building_id]
    pool = pool[(pool.building_id.map(y.isna().mean()) <= 0.01) & (pool.building_id.map(y.eq(0).mean()) <= 0.01)]
    pool["gap"] = (pool.sqm - meta.set_index("building_id").sqm[fe.BUILDING]).abs()
    return pool.sort_values("gap").groupby("site_id").head(PER_SITE).sort_values(["site_id", "building_id"])


def one(job) -> list[dict]:
    building, site, y, weather, chosen = job
    calendar = im.load_calendar() if site == "Robin" else None
    rows = []
    for h in fe.HORIZONS:
        data = im.frame_for(y, weather, h, calendar)
        x, target, time, real = data
        span = (fe.TRAIN_END, fe.TEST_END)
        p = pd.DataFrame({
            "first_version": im.fit_predict(data, im.select_columns(x, "none"), im.FIRST_SETTINGS, *span),
            "improved": im.fit_predict(data, im.select_columns(x, chosen[h]["calendar_group"]), chosen[h]["settings"], *span)})
        at_target = lambda s: pd.Series(s.to_numpy(), index=time).reindex(p.index)
        p["actual_kWh"], p["real"] = at_target(target), pd.Series(real, index=time).reindex(p.index)
        base = {k: at_target(s) for k, s in fe.baselines(y, h).items()}
        base["same_hour_same_day_type"] = at_target(x.lag_same_day_type).fillna(base["same_hour_yesterday"])
        p = p.join(pd.DataFrame(base))
        p = p[p.real].dropna(subset=[*base, "actual_kWh"]).rename_axis("target_time").reset_index()
        errors = {n: fe.score(p.actual_kWh, p[n])["nMAE_pct"] for n in [*base, "first_version", "improved"]}
        best = min(base, key=errors.get)
        gain = lambda ref: fe.improvement_ci(p, "improved", ref)
        vs_base, vs_first = gain(best), gain("first_version")
        rows.append({"building_id": building, "site_id": site, "horizon_hours": h, "test_hours": len(p),
                     "mean_kWh": p.actual_kWh.mean(), "best_baseline": best, "baseline_nMAE_pct": errors[best],
                     "first_version_nMAE_pct": errors["first_version"], "improved_nMAE_pct": errors["improved"],
                     **{f"vs_baseline_{k}": v for k, v in vs_base.items()},
                     **{f"vs_first_{k}": v for k, v in vs_first.items()}})
    return rows


def verdict(low: float, high: float) -> str:
    return "better" if low > 0 else "worse" if high < 0 else "not clear"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("building-data-genome-project-2/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/improved"))
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    args = ap.parse_args()
    chosen = {int(h): v for h, v in json.loads((args.out_dir / "chosen_settings.json").read_text()).items()}
    meta = pd.read_csv(args.data_dir / "metadata" / "metadata.csv")
    meters = pd.read_csv(args.data_dir / "meters" / "cleaned" / "electricity_cleaned.csv",
                         index_col="timestamp", parse_dates=True).sort_index().asfreq("h")
    weather = pd.read_csv(args.data_dir / "weather" / "weather.csv", parse_dates=["timestamp"])
    weather = {s: w.drop(columns="site_id").set_index("timestamp").sort_index() for s, w in weather.groupby("site_id")}
    picked = choose_buildings(meta, meters)
    jobs = [(b.building_id, b.site_id, meters[b.building_id].rename("actual_kWh"), weather[b.site_id], chosen)
            for b in picked.itertuples()]
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame([r for rows in pool.map(one, jobs) for r in rows])
    for ref in ("baseline", "first"):
        table[f"vs_{ref}"] = [verdict(a, b) for a, b in zip(table[f"vs_{ref}_ci95_low"], table[f"vs_{ref}_ci95_high"])]
    table = table.merge(picked[["building_id", "sub_primaryspaceusage", "sqm"]], on="building_id")
    table = table.sort_values(["horizon_hours", "site_id", "building_id"])
    table.to_csv(args.out_dir / "more_buildings_2017.csv", index=False)
    print(table[["building_id", "horizon_hours", "best_baseline", "baseline_nMAE_pct", "first_version_nMAE_pct",
                 "improved_nMAE_pct", "vs_baseline_improvement_pct", "vs_baseline", "vs_first_improvement_pct",
                 "vs_first"]].round(1).to_string(index=False))
    print(table.groupby("horizon_hours")[["vs_baseline", "vs_first"]].agg(lambda s: s.value_counts().to_dict()).to_string())


if __name__ == "__main__":
    main()
