"""Leakage-checked electricity forecasting experiments for one BDG2 building.

Run:  python forecasting_experiments.py --data-dir building-data-genome-project-2/data

Train period: target hours in 2016. Test period: target hours in 2017.
Horizons: 1 hour and 24 hours.

Compared:
  * simple baselines (last value, same hour yesterday, same hour last week)
  * ridge regression (linear reference model)
  * histogram gradient boosting with four feature sets

Two treatments of long constant runs in the meter data:
  * raw       data used exactly as published by BDG2
  * screened  flagged hours are removed from the training targets AND hidden
              from the lag inputs, using only what is known at issue time

Every forecast is scored twice: on all test hours, and on "genuine" test hours,
which leave out hours that sit inside a flagged constant run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BUILDING = "Robin_education_Leslie"
MIN_RUN = 6                       # identical readings in a row that count as a flagged run
HORIZONS = (1, 24)
FEATURE_SETS = ("calendar", "calendar_weather", "calendar_lags", "calendar_weather_lags")
CALENDAR = ["target_hour", "target_weekday", "target_month", "target_is_weekend"]
TRAIN_END = pd.Timestamp("2017-01-01")
TEST_END = pd.Timestamp("2018-01-01")
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


# ---------------------------------------------------------------- data
def load_data(data_dir: Path, building: str = BUILDING) -> tuple[pd.Series, pd.DataFrame, dict]:
    data_dir = Path(data_dir)
    meta = pd.read_csv(data_dir / "metadata" / "metadata.csv")
    record = meta.loc[meta.building_id.eq(building)]
    if record.empty:
        raise ValueError(f"{building} is not in the BDG2 metadata")
    record = record.iloc[0].to_dict()
    meters = pd.read_csv(data_dir / "meters" / "cleaned" / "electricity_cleaned.csv",
                         usecols=["timestamp", building], index_col="timestamp", parse_dates=True)
    y = meters[building].sort_index().asfreq("h").rename("actual_kWh")
    weather = pd.read_csv(data_dir / "weather" / "weather.csv", parse_dates=["timestamp"])
    weather = (weather.loc[weather.site_id.eq(record["site_id"])]
               .drop(columns="site_id").set_index("timestamp").sort_index())
    return y, weather, record


# ---------------------------------------------------------------- constant runs
def flag_runs(y: pd.Series, min_run: int = MIN_RUN) -> pd.Series:
    """Every reading inside a run of >= min_run identical values (looks at the whole run)."""
    run_id = y.ne(y.shift()).cumsum()
    return y.groupby(run_id).transform("size").ge(min_run) & y.notna()


def flag_runs_causal(y: pd.Series, min_run: int = MIN_RUN) -> pd.Series:
    """Flag a reading only once the run is already min_run long, as a live system could."""
    run_id = y.ne(y.shift()).cumsum()
    return y.groupby(run_id).cumcount().ge(min_run - 1) & y.notna()


def list_events(y: pd.Series, flagged: pd.Series) -> pd.DataFrame:
    run_id = y.ne(y.shift()).cumsum()
    rows = [{"start": g.index.min(), "end": g.index.max(), "readings": len(g), "value_kWh": g.iloc[0]}
            for _, g in y[flagged].groupby(run_id[flagged])]
    return pd.DataFrame(rows, columns=["start", "end", "readings", "value_kWh"])


# ---------------------------------------------------------------- features
def make_design(y: pd.Series, weather: pd.DataFrame, horizon: int, feature_set: str,
                treatment: str = "raw", min_run: int = MIN_RUN) -> pd.DataFrame:
    """One row per issue time t, holding only information available at t.

    The label for row t is y[t + horizon] and is built separately in run_building().
    """
    issue = y.index
    target_time = issue + pd.Timedelta(hours=horizon)
    x = pd.DataFrame({"target_hour": target_time.hour, "target_weekday": target_time.day_of_week,
                      "target_month": target_time.month,
                      "target_is_weekend": (target_time.day_of_week >= 5).astype(int)}, index=issue)
    if "weather" in feature_set:
        x = x.join(weather.reindex(issue))          # weather observed at issue time, never at t+h
    if "lags" in feature_set:
        past = y if treatment == "raw" else y.mask(flag_runs_causal(y, min_run))
        for lag in ((1, 24, 168) if horizon == 1 else (24, 48, 168)):
            x[f"lag_{lag}h"] = past.shift(lag - horizon)   # lag counted back from the target hour
        x["rolling_mean_24h"] = past.rolling(24, min_periods=12).mean()
        x["rolling_mean_168h"] = past.rolling(168, min_periods=84).mean()
    return x.replace([np.inf, -np.inf], np.nan)


def baselines(y: pd.Series, horizon: int) -> dict[str, pd.Series]:
    """Baseline forecasts indexed by issue time."""
    out = {"same_hour_yesterday": y.shift(24 - horizon), "same_hour_last_week": y.shift(168 - horizon)}
    if horizon == 1:
        out = {"last_value": y, **out}
    return out


# ---------------------------------------------------------------- models
def make_boosting() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=42)


def make_ridge(columns) -> object:
    numeric = [c for c in columns if c not in CALENDAR]
    parts = [("calendar", OneHotEncoder(handle_unknown="ignore"), CALENDAR)]
    if numeric:
        parts.append(("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric))
    return make_pipeline(ColumnTransformer(parts), Ridge(alpha=1.0))


# ---------------------------------------------------------------- scoring
def score(actual, predicted) -> dict:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    ok = np.isfinite(a) & np.isfinite(p)
    a, p = a[ok], p[ok]
    err = p - a
    return {"n_test": int(ok.sum()), "MAE_kWh": np.abs(err).mean(), "RMSE_kWh": np.sqrt((err ** 2).mean()),
            "sMAPE_pct": 200 * np.mean(np.abs(err) / (np.abs(a) + np.abs(p) + 1e-8)),
            "nMAE_pct": 100 * np.abs(err).mean() / a.mean()}


def improvement_ci(frame: pd.DataFrame, model: str, reference: str, n_boot: int = 2000) -> dict:
    """MAE reduction of model vs reference with a 95% interval from resampling whole weeks."""
    part = frame[["target_time", "actual_kWh", model, reference]].dropna()
    week = (part.target_time - TRAIN_END).dt.days // 7
    e_model = (part[model] - part.actual_kWh).abs().groupby(week).sum().to_numpy()
    e_ref = (part[reference] - part.actual_kWh).abs().groupby(week).sum().to_numpy()
    pick = np.random.default_rng(42).integers(0, len(e_ref), (n_boot, len(e_ref)))
    boot = 100 * (1 - e_model[pick].sum(1) / e_ref[pick].sum(1))
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"improvement_pct": 100 * (1 - e_model.sum() / e_ref.sum()), "ci95_low": low, "ci95_high": high}


# ---------------------------------------------------------------- experiment
def run_building(y: pd.Series, weather: pd.DataFrame, feature_sets=FEATURE_SETS,
                 treatments=("raw", "screened"), ridge: bool = True,
                 min_run: int = MIN_RUN) -> pd.DataFrame:
    """Return one wide row per test hour and horizon, with a column for every forecast."""
    flagged = flag_runs(y, min_run)
    # Scoring always uses the default rule so that results stay comparable.
    flagged_for_scoring = flag_runs(y, MIN_RUN)
    frames = []
    for h in HORIZONS:
        target = y.shift(-h)
        target_time = y.index + pd.Timedelta(hours=h)
        in_train = (target_time < TRAIN_END) & target.notna().to_numpy()
        in_test = (target_time >= TRAIN_END) & (target_time < TEST_END) & target.notna().to_numpy()
        label_flag = flagged.shift(-h, fill_value=False).to_numpy()
        out = pd.DataFrame({"horizon_hours": h, "issue_time": y.index[in_test],
                            "target_time": target_time[in_test], "actual_kWh": target[in_test].to_numpy(),
                            "flagged": flagged_for_scoring.shift(-h, fill_value=False).to_numpy()[in_test]})
        for name, series in baselines(y, h).items():
            out[name] = series[in_test].to_numpy()
        for treatment in treatments:
            train = in_train & ~label_flag if treatment == "screened" else in_train
            for fs in feature_sets:
                x = make_design(y, weather, h, fs, treatment, min_run)
                x = x.loc[:, x[train].notna().any()]           # drop inputs with no data at all
                models = {"boosting": make_boosting()}
                if ridge and fs == "calendar_weather_lags":
                    models["ridge"] = make_ridge(x.columns)
                for name, model in models.items():
                    model.fit(x[train], target[train])
                    out[f"{name}|{fs}|{treatment}"] = model.predict(x[in_test])
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def forecast_columns(frame: pd.DataFrame) -> list[str]:
    skip = {"horizon_hours", "issue_time", "target_time", "actual_kWh", "flagged"}
    return [c for c in frame.columns if c not in skip]


def summarise(wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, part in wide.groupby("horizon_hours"):
        for scope, sub in (("all", part), ("genuine", part[~part.flagged])):
            for col in forecast_columns(part):
                if sub[col].notna().any():
                    model, features, training = (col.split("|") + ["", ""])[:3]
                    rows.append({"horizon_hours": h, "scored_on": scope, "model": model,
                                 "features": features, "training": training, **score(sub.actual_kWh, sub[col])})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("building-data-genome-project-2/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/robin_education_leslie"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    y, weather, meta = load_data(args.data_dir)
    flagged = flag_runs(y)
    pd.DataFrame({"timestamp": y.index, "electricity_kWh": y.values, "candidate_freeze": flagged.values}
                 ).to_csv(args.out_dir / "freeze_flags.csv", index=False)
    list_events(y, flagged).to_csv(args.out_dir / "freeze_events.csv", index=False)

    wide = run_building(y, weather)
    wide.to_csv(args.out_dir / "experiment_predictions.csv", index=False, float_format="%.2f")
    metrics = summarise(wide)
    metrics.to_csv(args.out_dir / "experiment_metrics.csv", index=False)

    # Improvement of the full model over the strongest baseline, on genuine hours
    gains = []
    for h, part in wide[~wide.flagged].groupby("horizon_hours"):
        base = "last_value" if h == 1 else "same_hour_yesterday"
        for treatment in ("raw", "screened"):
            col = f"boosting|calendar_weather_lags|{treatment}"
            gains.append({"horizon_hours": h, "model": col, "reference": base, **improvement_ci(part, col, base)})
        gains.append({"horizon_hours": h, "model": "boosting|calendar_weather_lags|screened",
                      "reference": "boosting|calendar_weather_lags|raw",
                      **improvement_ci(part, "boosting|calendar_weather_lags|screened",
                                       "boosting|calendar_weather_lags|raw")})
        gains.append({"horizon_hours": h, "model": "boosting|calendar_weather_lags|screened",
                      "reference": "boosting|calendar_lags|screened",
                      **improvement_ci(part, "boosting|calendar_weather_lags|screened",
                                       "boosting|calendar_lags|screened")})
    pd.DataFrame(gains).to_csv(args.out_dir / "improvement_intervals.csv", index=False)

    # Errors by weekday and season for the full screened model
    best = wide[~wide.flagged].copy()
    best["abs_error"] = (best["boosting|calendar_weather_lags|screened"] - best.actual_kWh).abs()
    best["weekday"] = best.target_time.dt.day_name()
    best["season"] = best.target_time.dt.month.map(SEASON)
    pd.concat([best.groupby(["horizon_hours", d]).abs_error.mean().rename("MAE_kWh").reset_index()
               .rename(columns={d: "group"}).assign(breakdown=d) for d in ("weekday", "season")]
              ).to_csv(args.out_dir / "error_breakdowns.csv", index=False)

    # How much does the run-length rule matter?
    rows = []
    for min_run in (3, 6, 12, 24):
        w = run_building(y, weather, ("calendar_weather_lags",), ("screened",), ridge=False, min_run=min_run)
        for h, part in w[~w.flagged].groupby("horizon_hours"):
            rows.append({"min_run": min_run, "flagged_hours": int(flag_runs(y, min_run).sum()), "horizon_hours": h,
                         **score(part.actual_kWh, part["boosting|calendar_weather_lags|screened"])})
    pd.DataFrame(rows).to_csv(args.out_dir / "threshold_sensitivity.csv", index=False)

    pd.set_option("display.width", 160)
    print(f"{BUILDING}: {meta['sqm']:.0f} m2, flagged hours {int(flagged.sum())} ({flagged.mean():.1%})")
    print(metrics.round(2).to_string(index=False))
    print(pd.DataFrame(gains).round(1).to_string(index=False))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("Saved to", args.out_dir.resolve())


if __name__ == "__main__":
    main()
