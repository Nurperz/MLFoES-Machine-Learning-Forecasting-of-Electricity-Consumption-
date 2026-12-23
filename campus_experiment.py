"""Repeat the same experiment on one comparable university building per BDG2 site.

Run:  python campus_experiment.py --data-dir building-data-genome-project-2/data

Selection rule, fixed before looking at any forecast error:
  1. metadata: Education building, College Laboratory or College Classroom
  2. electricity series: at most 1% missing and at most 1% zero readings
  3. one building per site, the one whose floor area is closest to the case building
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker process; must be set before sklearn loads

import pandas as pd

import forecasting_experiments as fe


def choose_buildings(data_dir: Path) -> pd.DataFrame:
    meta = pd.read_csv(data_dir / "metadata" / "metadata.csv")
    header = pd.read_csv(data_dir / "meters" / "cleaned" / "electricity_cleaned.csv", nrows=0).columns
    pool = meta[meta.primaryspaceusage.eq("Education")
                & meta.sub_primaryspaceusage.isin(["College Laboratory", "College Classroom"])
                & meta.building_id.isin(header)].copy()
    y = pd.read_csv(data_dir / "meters" / "cleaned" / "electricity_cleaned.csv", usecols=list(pool.building_id))
    pool["missing"] = pool.building_id.map(y.isna().mean())
    pool["zero"] = pool.building_id.map(y.eq(0).mean())
    pool = pool[(pool.missing <= 0.01) & (pool.zero <= 0.01)]
    case_area = meta.set_index("building_id").sqm[fe.BUILDING]
    pool["gap"] = (pool.sqm - case_area).abs()
    return (pool.sort_values("gap").drop_duplicates("site_id")
            [["building_id", "site_id", "sub_primaryspaceusage", "timezone", "sqm", "missing"]].sort_values("site_id"))


def one(job):
    data_dir, building = job
    y, weather, _ = fe.load_data(data_dir, building)
    wide = fe.run_building(y, weather, ("calendar_weather_lags",), ("screened",), ridge=False)
    wide = wide[~wide.flagged]
    rows = []
    for h, part in wide.groupby("horizon_hours"):
        names = [c for c in fe.forecast_columns(part) if "|" not in c and part[c].notna().any()]
        base = {n: fe.score(part.actual_kWh, part[n])["nMAE_pct"] for n in names}
        best = min(base, key=base.get)
        model = "boosting|calendar_weather_lags|screened"
        rows.append({"building_id": building, "horizon_hours": h, "mean_kWh": part.actual_kWh.mean(),
                     "flagged_pct": 100 * fe.flag_runs(y).mean(), "best_baseline": best,
                     "baseline_nMAE_pct": base[best],
                     "model_nMAE_pct": fe.score(part.actual_kWh, part[model])["nMAE_pct"],
                     **fe.improvement_ci(part, model, best)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("building-data-genome-project-2/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/campus"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    chosen = choose_buildings(args.data_dir)
    print(chosen.round(3).to_string(index=False))
    with ProcessPoolExecutor(2) as pool:
        rows = [r for part in pool.map(one, [(args.data_dir, b) for b in chosen.building_id]) for r in part]
    table = pd.DataFrame(rows).merge(chosen, on="building_id").sort_values(["horizon_hours", "site_id"])
    table.to_csv(args.out_dir / "campus_results.csv", index=False)
    print(table.drop(columns=["timezone"]).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
