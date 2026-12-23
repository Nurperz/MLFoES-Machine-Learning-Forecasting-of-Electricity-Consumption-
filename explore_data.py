"""Exploratory figures and the site-wide check of the constant runs.

Run:  python explore_data.py --data-dir building-data-genome-project-2/data
Run it after forecasting_experiments.py, because the last figure uses its predictions.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

import forecasting_experiments as fe

INK, TEAL, AMBER, GREY = "#1F2D3A", "#0B7A75", "#D9822B", "#9AA5B1"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "text.color": INK, "axes.labelcolor": INK, "savefig.dpi": 160, "figure.constrained_layout.use": True})


def save(fig, path) -> None:
    """PNG for slides, vector PDF for the LaTeX report."""
    for ext in (".png", ".pdf"):
        fig.savefig(path.with_suffix(ext))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("building-data-genome-project-2/data"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/robin_education_leslie"))
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    y, weather, meta = fe.load_data(a.data_dir)
    flagged = fe.flag_runs(y)
    clean = y[~flagged]

    # 1. full series with flagged hours
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(y.where(~flagged), color=TEAL, lw=0.5, label="Hourly reading")
    ax.plot(y.where(flagged), color=AMBER, lw=2.5, label="Constant run of 6+ hours")
    ax.set(ylabel="Electricity (kWh per hour)", title="Hourly electricity, 2016-2017", ylim=(0, None))
    ax.legend(frameon=False, ncol=2, loc="lower right")
    save(fig, a.out_dir / "fig_series")

    # 2. how many meters on the same site are constant at the same time
    path = a.data_dir / "meters" / "cleaned" / "electricity_cleaned.csv"
    cols = [c for c in pd.read_csv(path, nrows=0).columns if c.startswith("Robin_")]
    site = pd.read_csv(path, usecols=["timestamp", *cols], index_col="timestamp", parse_dates=True)
    count = site.apply(fe.flag_runs).sum(axis=1).rename("constant_meters")
    count.to_csv(a.out_dir / "site_constant_meters.csv")
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.fill_between(count.index, count, color=AMBER, lw=0, step="post")
    ax.set(ylabel=f"Meters (of {len(cols)})", ylim=(0, len(cols)),
           title="Electricity meters on the Robin site inside a constant run")
    save(fig, a.out_dir / "fig_site_constant")

    events = pd.read_csv(a.out_dir / "freeze_events.csv", parse_dates=["start", "end"])
    events["other_site_meters_constant"] = [
        int((site.loc[r.start:r.end].drop(columns=fe.BUILDING).nunique(dropna=False) == 1).sum()) for r in events.itertuples()]
    events["other_site_meters"] = len(cols) - 1
    events.to_csv(a.out_dir / "freeze_events.csv", index=False)

    # 3. weekly profile
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for name, days, colour in (("Monday-Friday", range(5), TEAL), ("Weekend", (5, 6), AMBER)):
        part = clean[clean.index.day_of_week.isin(days)]
        ax.plot(part.groupby(part.index.hour).mean(), color=colour, lw=2.5, label=name)
    ax.set(xlabel="Hour of day", ylabel="Mean kWh per hour", title="Daily profile without flagged hours",
           ylim=(0, None), xticks=range(0, 24, 3))
    ax.legend(frameon=False)
    save(fig, a.out_dir / "fig_daily_profile")

    # 4. temperature
    temp = weather["airTemperature"].reindex(clean.index)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.scatter(temp, clean, s=4, alpha=0.2, color=TEAL, lw=0, rasterized=True)
    ax.set(xlabel="Air temperature (°C)", ylabel="kWh per hour",
           title=f"Temperature and load (correlation {temp.corr(clean):.2f})")
    save(fig, a.out_dir / "fig_temperature")

    # 5. the unflagged test week whose errors are closest to the 2017 average
    p = pd.read_csv(a.out_dir / "experiment_predictions.csv", parse_dates=["target_time"]).set_index("target_time")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    week = p[p.horizon_hours.eq(24)].loc["2017-07-17":"2017-07-23"]
    ax.plot(week.actual_kWh, color=INK, lw=2, label="Actual")
    ax.plot(week["same_hour_yesterday"], color=GREY, lw=1.5, label="Baseline: same hour yesterday")
    ax.plot(week["boosting|calendar_weather_lags|screened"], color=TEAL, lw=2, label="Gradient boosting")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.set(ylabel="kWh per hour", title="24-hour-ahead forecasts, 17-23 July 2017 (a week with typical error)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, a.out_dir / "fig_forecast_week")

    w = weather.reindex(y.index).isna().mean().mul(100).round(1)
    summary = {"building": fe.BUILDING, "use": meta["sub_primaryspaceusage"], "sqm": meta["sqm"], "hours": len(y),
               "missing_hours": int(y.isna().sum()), "flagged_hours": int(flagged.sum()),
               "flagged_hours_2017": int(flagged["2017"].sum()), "events": len(events),
               "mean_kWh_clean": round(clean.mean(), 1), "min": y.min(), "max": y.max(),
               "temperature_correlation": round(temp.corr(clean), 3),
               **{f"weather_missing_pct_{k}": v for k, v in w.items()}}
    pd.Series(summary).to_json(a.out_dir / "eda_summary.json", indent=2)
    print(pd.Series(summary).to_string()); print(events.to_string())


if __name__ == "__main__":
    main()
