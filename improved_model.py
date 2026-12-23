"""Improved forecasting model: tuning, university calendar and forecast ranges.

Run:  python improved_model.py --data-dir building-data-genome-project-2/data

Every choice is made on 2016 only. 2017 is used once, at the end, to score the choices.
The first version (forecasting_experiments.py) and its saved results are not changed.

  Step 1  tune the gradient boosting settings on four validation periods inside 2016
  Step 2  choose which calendar inputs to add, on the same four periods
  Step 3  build a 90% range from the errors made in those periods
  Step 4  train on all of 2016 and score on 2017
  Step 5  measure which inputs the final model relies on and where it fails
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker process; must be set before sklearn loads

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import forecasting_experiments as fe

CALENDAR_FILE = Path(__file__).with_name("ucl_calendar.csv")
# (validation start, validation end). Each model is trained only on the part of 2016 before the start.
FOLDS = [("2016-05-01", "2016-07-01"), ("2016-07-01", "2016-09-01"),
         ("2016-09-01", "2016-11-01"), ("2016-11-01", "2017-01-01")]
FOLDS = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in FOLDS]
FIRST_SETTINGS = dict(loss="squared_error", max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                      min_samples_leaf=20, l2_regularization=1.0, max_features=1.0)
SEARCH = dict(loss=["squared_error", "absolute_error"], max_iter=[100, 200, 300, 500],
              learning_rate=[0.02, 0.04, 0.06, 0.1], max_leaf_nodes=[7, 15, 31, 63],
              min_samples_leaf=[10, 20, 40, 80], l2_regularization=[0.0, 1.0, 10.0], max_features=[0.3, 0.6, 1.0])
N_SETTINGS = 40
CALENDAR_GROUPS = {
    "none": [],
    "closures": ["target_closed", "day_before_closed", "week_before_closed"],
    "term": ["target_in_term"],
    "same_day_type": ["lag_same_day_type"],
    "all": ["target_closed", "day_before_closed", "week_before_closed", "target_in_term", "lag_same_day_type"],
}
COVERAGE = 0.90


# ---------------------------------------------------------------- calendar
def load_calendar(path: Path = CALENDAR_FILE, published_only: bool = False) -> dict[str, set]:
    table = pd.read_csv(path, parse_dates=["start", "end"])
    if published_only:
        table = table[table.status.eq("published")]
    return {kind: {d for r in part.itertuples() for d in pd.date_range(r.start, r.end)}
            for kind, part in table.groupby("kind")}


def in_days(times: pd.DatetimeIndex, days: set) -> np.ndarray:
    return times.normalize().isin(list(days))


def make_design(y, weather, horizon: int, calendar: dict | None = None) -> pd.DataFrame:
    """Inputs of the first version plus the calendar inputs. Without a calendar, only weekends count as days off."""
    calendar = calendar or {"closed": set(), "term": set()}
    x = fe.make_design(y, weather, horizon, "calendar_weather_lags", "screened")
    target = y.index + pd.Timedelta(hours=horizon)
    closed = lambda times: in_days(times, calendar["closed"])
    day_off = lambda times: closed(times) | (times.day_of_week >= 5)
    x["target_closed"] = closed(target).astype(int)
    x["day_before_closed"] = closed(target - pd.Timedelta(days=1)).astype(int)
    x["week_before_closed"] = closed(target - pd.Timedelta(days=7)).astype(int)
    x["target_in_term"] = in_days(target, calendar["term"]).astype(int)
    # Load at the same hour on the latest earlier day of the same type (working day or day off).
    # For a Monday this is Friday, not Sunday.
    past = y.mask(fe.flag_runs_causal(y))
    same = pd.Series(np.nan, index=y.index)
    for days in range(1, 15):
        match = day_off(target) == day_off(target - pd.Timedelta(days=days))
        same = same.fillna(past.shift(24 * days - horizon).where(match))
    x["lag_same_day_type"] = same
    return x


def select_columns(x: pd.DataFrame, group: str) -> list[str]:
    return [c for c in x.columns if c not in CALENDAR_GROUPS["all"] or c in CALENDAR_GROUPS[group]]


# ---------------------------------------------------------------- training
def make_model(settings: dict) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(random_state=42, early_stopping=False, **settings)


def frame_for(y, weather, horizon, calendar):
    """Inputs, target, target time and a mask of real (not repeated) target readings."""
    x = make_design(y, weather, horizon, calendar)
    target = y.shift(-horizon)
    real = target.notna().to_numpy() & ~fe.flag_runs(y).shift(-horizon, fill_value=False).to_numpy()
    return x, target, y.index + pd.Timedelta(hours=horizon), real


def fit_predict(data, columns, settings, start, end) -> pd.Series:
    """Train on real target hours before `start`, forecast target hours from `start` up to `end`."""
    x, target, time, real = data
    train, test = real & (time < start), (time >= start) & (time < end) & target.notna().to_numpy()
    columns = [c for c in columns if x.loc[train, c].notna().any()]
    model = make_model(settings).fit(x.loc[train, columns], target[train])
    return pd.Series(model.predict(x.loc[test, columns]), index=time[test])


def validate(data, columns, settings) -> dict:
    """Error on the four validation periods. Repeated readings are not scored."""
    _, target, time, real = data
    actual = pd.Series(target.to_numpy(), index=time)[real]
    errors = [(fit_predict(data, columns, settings, a, b) - actual).dropna().abs() for a, b in FOLDS]
    return {"validation_MAE_kWh": pd.concat(errors).mean(),
            **{f"MAE_{a:%b}_{b - pd.Timedelta(days=1):%b}": e.mean() for (a, b), e in zip(FOLDS, errors)}}


def candidate_settings() -> list[dict]:
    rng = np.random.default_rng(42)
    seen = [FIRST_SETTINGS]
    while len(seen) < N_SETTINGS + 1:
        s = {k: v[rng.integers(len(v))] for k, v in SEARCH.items()}
        if s not in seen:
            seen.append(s)
    return seen


_data = {}


def _init(y, weather, calendar):
    for h in fe.HORIZONS:
        _data[h] = frame_for(y, weather, h, calendar)


def _job(job):
    h, group, settings = job
    return validate(_data[h], select_columns(_data[h][0], group), settings)


def choose(y, weather, calendar, workers: int):
    """Steps 1 and 2. The function cuts the data at the end of 2016, so 2017 cannot influence a choice."""
    y, weather = y[y.index < fe.TRAIN_END], weather[weather.index < fe.TRAIN_END]
    settings = candidate_settings()
    chosen = {}
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(y, weather, calendar)) as pool:
        jobs = [(h, "none", s) for h in fe.HORIZONS for s in settings]
        tuning = pd.DataFrame([{"horizon_hours": h, **s, **r} for (h, _, s), r in zip(jobs, pool.map(_job, jobs))])
        tuning["first_version"] = [s == FIRST_SETTINGS for _, _, s in jobs]
        for h in fe.HORIZONS:
            best = tuning[tuning.horizon_hours.eq(h)].validation_MAE_kWh.idxmin()
            chosen[h] = {"settings": jobs[best][2]}
        jobs = [(h, g, chosen[h]["settings"]) for h in fe.HORIZONS for g in CALENDAR_GROUPS]
        groups = pd.DataFrame([{"horizon_hours": h, "added_inputs": g, **r}
                               for (h, g, _), r in zip(jobs, pool.map(_job, jobs))])
    for h in fe.HORIZONS:
        part = groups[groups.horizon_hours.eq(h)]
        chosen[h]["calendar_group"] = part.loc[part.validation_MAE_kWh.idxmin(), "added_inputs"]
    return chosen, tuning, groups


# ---------------------------------------------------------------- ranges
def quantile_settings(settings: dict, q: float) -> dict:
    return {**settings, "loss": "quantile", "quantile": q}


def conformal_margin(scores, coverage: float = COVERAGE) -> float:
    """The value that `coverage` of the validation scores stay below (with the usual small-sample correction)."""
    s = np.sort(np.asarray(scores, float))
    return s[min(len(s) - 1, int(np.ceil((len(s) + 1) * coverage)) - 1)]


def range_forecasts(data, columns, settings, start, end) -> pd.DataFrame:
    tail = (1 - COVERAGE) / 2
    mid = fit_predict(data, columns, settings, start, end)
    low = fit_predict(data, columns, quantile_settings(settings, tail), start, end)
    high = fit_predict(data, columns, quantile_settings(settings, 1 - tail), start, end)
    _, target, time, real = data
    keep = pd.DataFrame({"actual": target.to_numpy(), "real": real}, index=time).loc[mid.index]
    return pd.DataFrame({"actual_kWh": keep.actual, "real": keep.real, "forecast": mid,
                         "q_low": np.minimum(low, high), "q_high": np.maximum(low, high)})


def apply_range(frame: pd.DataFrame, method: str, calibration: pd.DataFrame) -> pd.DataFrame:
    """'fixed': forecast +/- one number. 'varying': two quantile models, widened by one number."""
    c = calibration[calibration.real]
    if method == "fixed":
        m = conformal_margin((c.actual_kWh - c.forecast).abs())
        low, high = frame.forecast - m, frame.forecast + m
    else:
        m = conformal_margin(np.maximum(c.q_low - c.actual_kWh, c.actual_kWh - c.q_high))
        low, high = frame.q_low - m, frame.q_high + m
    # The central forecast must lie inside its own range.
    return pd.DataFrame({"low": np.minimum(low, frame.forecast), "high": np.maximum(high, frame.forecast)})


def range_score(actual, low, high) -> dict:
    """Coverage, mean width, and the interval score (width plus a penalty for each miss; lower is better)."""
    miss = np.maximum(low - actual, 0) + np.maximum(actual - high, 0)
    return {"coverage_pct": 100 * (miss == 0).mean(), "mean_width_kWh": (high - low).mean(),
            "interval_score": ((high - low) + 2 / (1 - COVERAGE) * miss).mean()}


def choose_range(folds: list[pd.DataFrame]):
    """Score each method on every period, with its margin taken from the other three periods."""
    rows = []
    for method in ("fixed", "varying"):
        parts = []
        for i, fold in enumerate(folds):
            r = apply_range(fold, method, pd.concat([f for j, f in enumerate(folds) if j != i]))
            parts.append(pd.concat([fold, r], axis=1)[fold.real])
        p = pd.concat(parts)
        rows.append({"method": method, **range_score(p.actual_kWh, p.low, p.high)})
    table = pd.DataFrame(rows)
    return table.loc[table.interval_score.idxmin(), "method"], table


# ---------------------------------------------------------------- explanation
INPUT_GROUPS = {
    "Past electricity use": lambda c: c.startswith(("lag_", "rolling_")),
    "Hour of day": lambda c: c == "target_hour",
    "Weekday / weekend": lambda c: c in ("target_weekday", "target_is_weekend"),
    "Month": lambda c: c == "target_month",
    "Closures and term": lambda c: c.endswith("_closed") or c == "target_in_term",
    "Weather": lambda c: True,
}


def input_group(column: str) -> str:
    return next(name for name, rule in INPUT_GROUPS.items() if rule(column))


def importance(model, x, actual, repeats: int = 10) -> pd.DataFrame:
    """How much the 2017 error grows when one group of inputs is shuffled between hours."""
    rng = np.random.default_rng(42)
    base = np.abs(model.predict(x) - actual).mean()
    rows = []
    for group in INPUT_GROUPS:
        cols = [c for c in x.columns if input_group(c) == group]
        if not cols:
            continue
        rise = []
        for _ in range(repeats):
            shuffled = x.copy()
            shuffled[cols] = x[cols].to_numpy()[rng.permutation(len(x))]
            rise.append(np.abs(model.predict(shuffled) - actual).mean() - base)
        rows.append({"input_group": group, "inputs": len(cols), "MAE_increase_kWh": np.mean(rise), "sd": np.std(rise)})
    return pd.DataFrame(rows).sort_values("MAE_increase_kWh", ascending=False)


def day_kind(times: pd.DatetimeIndex, calendar: dict) -> np.ndarray:
    off = lambda t: in_days(t, calendar["closed"]) | (t.day_of_week >= 5)
    closed, day_before = in_days(times, calendar["closed"]), off(times - pd.Timedelta(days=1))
    return np.select([closed, times.day_of_week >= 5, day_before],
                     ["closed day", "weekend", "first working day after a break"], "other working day")


# ---------------------------------------------------------------- main
def run_final(y, weather, calendar, chosen):
    """Steps 3 to 5. Returns predictions for 2017 and the tables that describe them."""
    predictions, ranges, importances = [], [], []
    for h in fe.HORIZONS:
        data = frame_for(y, weather, h, calendar)
        x, target, time, real = data
        best, group = chosen[h]["settings"], chosen[h]["calendar_group"]
        plain, extra = select_columns(x, "none"), select_columns(x, group)
        out = range_forecasts(data, extra, best, fe.TRAIN_END, fe.TEST_END)
        folds = [range_forecasts(data, extra, best, a, b) for a, b in FOLDS]
        method, table = choose_range(folds)
        chosen[h]["range_method"] = method
        ranges.append(table.assign(horizon_hours=h, period="2016 validation", chosen=table.method.eq(method)))
        calibration, test_rows = pd.concat(folds), []
        for m in ("fixed", "varying"):
            r = apply_range(out, m, calibration)
            test_rows.append({"method": m, **range_score(out.actual_kWh[out.real], r.low[out.real], r.high[out.real])})
            if m == method:
                out["low"], out["high"] = r.low, r.high
        test_rows = pd.DataFrame(test_rows)
        ranges.append(test_rows.assign(horizon_hours=h, period="2017 test", chosen=test_rows.method.eq(method)))

        out = out.rename(columns={"forecast": "tuned_calendar"}).drop(columns=["q_low", "q_high"])
        out["first_version"] = fit_predict(data, plain, FIRST_SETTINGS, fe.TRAIN_END, fe.TEST_END)
        out["tuned"] = fit_predict(data, plain, best, fe.TRAIN_END, fe.TEST_END)
        out["calendar"] = fit_predict(data, extra, FIRST_SETTINGS, fe.TRAIN_END, fe.TEST_END)
        # What the final model would score with less calendar knowledge
        for name, less in {"only_published_dates": load_calendar(published_only=True), "only_weekends": None}.items():
            out[name] = fit_predict(frame_for(y, weather, h, less), extra, best, fe.TRAIN_END, fe.TEST_END)
        for name, s in fe.baselines(y, h).items():
            out[name] = pd.Series(s.to_numpy(), index=time).reindex(out.index)
        same_type = pd.Series(x.lag_same_day_type.to_numpy(), index=time).reindex(out.index)
        out["same_hour_same_day_type"] = same_type.fillna(out.same_hour_yesterday)
        out["day_kind"] = day_kind(out.index, calendar)
        predictions.append(out.rename_axis("target_time").reset_index().assign(horizon_hours=h))

        train = real & (time < fe.TRAIN_END)
        test = real & (time >= fe.TRAIN_END) & (time < fe.TEST_END)
        extra = [c for c in extra if x.loc[train, c].notna().any()]
        model = make_model(best).fit(x.loc[train, extra], target[train])
        importances.append(importance(model, x.loc[test, extra], target[test].to_numpy()).assign(horizon_hours=h))
    return pd.concat(predictions, ignore_index=True), pd.concat(ranges), pd.concat(importances)


VERSIONS = ["first_version", "tuned", "calendar", "tuned_calendar"]
STRONG_BASELINE = "same_hour_same_day_type"


def summarise(p: pd.DataFrame):
    p = p[p.real]
    metrics, gains, kinds = [], [], []
    for h, part in p.groupby("horizon_hours"):
        base = "last_value" if h == 1 else "same_hour_yesterday"
        for v in [base, STRONG_BASELINE, *VERSIONS, "only_published_dates", "only_weekends"]:
            metrics.append({"horizon_hours": h, "version": v, **fe.score(part.actual_kWh, part[v])})
        for v, ref in [(v, "first_version") for v in VERSIONS[1:]] + [("tuned_calendar", "tuned"), ("tuned_calendar", base),
                                                                       ("tuned_calendar", STRONG_BASELINE)]:
            gains.append({"horizon_hours": h, "version": v, "reference": ref, **fe.improvement_ci(part, v, ref)})
        for kind, k in part.groupby("day_kind"):
            kinds.append({"horizon_hours": h, "day_kind": kind, "hours": len(k),
                          **{f"MAE_{v}": (k[v] - k.actual_kWh).abs().mean() for v in [base, STRONG_BASELINE, *VERSIONS]},
                          "coverage_pct": 100 * k.actual_kWh.between(k.low, k.high).mean()})
    return pd.DataFrame(metrics), pd.DataFrame(gains), pd.DataFrame(kinds)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("building-data-genome-project-2/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/improved"))
    ap.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    ap.add_argument("--skip-tuning", action="store_true", help="reuse chosen_settings.json (steps 1 and 2 are slow)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    y, weather, _ = fe.load_data(args.data_dir)
    calendar = load_calendar()

    choice_file, tables = args.out_dir / "chosen_settings.json", {}
    if args.skip_tuning:
        chosen = {int(h): v for h, v in json.loads(choice_file.read_text()).items()}
    else:
        chosen, tuning, groups = choose(y, weather, calendar, args.workers)
        tables = {"tuning_2016": tuning.sort_values(["horizon_hours", "validation_MAE_kWh"]),
                  "calendar_choice_2016": groups}
    predictions, ranges, importances = run_final(y, weather, calendar, chosen)
    metrics, gains, kinds = summarise(predictions)

    predictions.to_csv(args.out_dir / "predictions_2017.csv", index=False, float_format="%.2f")
    for name, table in {**tables, "metrics_2017": metrics, "improvement_2017": gains,
                        "errors_by_day_kind_2017": kinds, "ranges": ranges, "importance_2017": importances}.items():
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
        if name != "tuning_2016":
            print(f"\n== {name}\n{table.round(2).to_string(index=False)}")
    choice_file.write_text(json.dumps(chosen, indent=2, default=lambda v: v.item()))
    print("\n== chosen on 2016\n" + json.dumps(chosen, indent=2, default=lambda v: v.item()))
    print("Saved to", args.out_dir.resolve())


if __name__ == "__main__":
    main()
