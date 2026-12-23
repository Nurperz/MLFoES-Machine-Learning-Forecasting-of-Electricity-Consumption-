"""Figures for the improved model.  Run after improved_model.py and more_buildings.py:  python improved_figures.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("reports/improved")
INK, TEAL, AMBER, GREY = "#1F2D3A", "#0B7A75", "#D9822B", "#9AA5B1"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": INK,
                     "axes.labelcolor": INK, "savefig.dpi": 160, "figure.constrained_layout.use": True})


def save(fig, name: str) -> None:
    for ext in (".png", ".pdf"):
        fig.savefig((OUT / name).with_suffix(ext))
    plt.close(fig)


def bars(ax, labels, values, colours, unit="") -> None:
    ax.barh(labels, values, color=colours, height=0.6)
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:.1f}{unit}", va="center")
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)


def main() -> None:
    m = pd.read_csv(OUT / "metrics_2017.csv")
    m = m[m.horizon_hours.eq(24)].set_index("version").MAE_kWh
    names = {"same_hour_yesterday": "Rule: same hour yesterday", "first_version": "First version of the model",
             "same_hour_same_day_type": "Rule: same hour, last similar day", "tuned": "Tuned settings only",
             "tuned_calendar": "Tuned settings + calendar (final)"}
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    bars(ax, list(names.values()), m[list(names)].tolist(), [GREY, TEAL, GREY, TEAL, TEAL])
    ax.set(xlabel="Mean error in 2017 (kWh)", title="24 hours ahead: grey = simple rule, green = model")
    save(fig, "fig_versions")

    p = pd.read_csv(OUT / "predictions_2017.csv", parse_dates=["target_time"])
    w = p[p.horizon_hours.eq(24)].set_index("target_time").loc["2017-08-21":"2017-09-03"]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(w.index, w.low, w.high, color=TEAL, alpha=0.2, lw=0, label="90% range")
    ax.plot(w.first_version, color=AMBER, lw=1.5, label="First version")
    ax.plot(w.tuned_calendar, color=TEAL, lw=2, label="Improved model")
    ax.plot(w.actual_kWh, color=INK, lw=2, label="Actual")
    ax.annotate("Bank holiday\nMon 28 Aug", (pd.Timestamp("2017-08-28 12:00"), 1320), ha="center")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.set(ylim=(None, 1420), ylabel="kWh per hour", title="24-hour-ahead forecasts around a bank holiday, 21 August to 3 September 2017")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, "fig_range")

    imp = pd.read_csv(OUT / "importance_2017.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, h in zip(axes, (1, 24)):
        part = imp[imp.horizon_hours.eq(h)].sort_values("MAE_increase_kWh", ascending=False)
        bars(ax, part.input_group.tolist(), part.MAE_increase_kWh.tolist(), TEAL)
        ax.set(xlabel="Extra error when shuffled (kWh)", title=f"{h} hour{'s' if h > 1 else ''} ahead")
    save(fig, "fig_importance")

    b = pd.read_csv(OUT / "more_buildings_2017.csv")
    b = b[b.horizon_hours.eq(24)].sort_values("vs_baseline_improvement_pct").reset_index(drop=True)
    off = b[b.vs_baseline_improvement_pct < -50]                  # far outside the axis: named in the text instead
    b = b.drop(off.index).reset_index(drop=True)
    colour = b.vs_baseline.map({"better": TEAL, "not clear": GREY, "worse": AMBER})
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.axvline(0, color=INK, lw=1)
    ax.hlines(b.index, b.vs_baseline_ci95_low, b.vs_baseline_ci95_high, color=colour, lw=2)
    for state, c in (("better", TEAL), ("not clear", GREY), ("worse", AMBER)):
        s = b[b.vs_baseline.eq(state)]
        ax.scatter(s.vs_baseline_improvement_pct, s.index, color=c, s=45, zorder=3, label=state.capitalize())
    ax.set_yticks(b.index, b.building_id.str.replace("_education_", " "))
    note = "".join(f"\nNot shown: {r.building_id.replace('_education_', ' ')}, {r.vs_baseline_improvement_pct:.0f}%"
                   for r in off.itertuples())
    ax.set(xlabel="Lower error than the best simple rule (%), with 95% interval" + note,
           title="24 hours ahead: improved model on other buildings")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig_more_buildings")


if __name__ == "__main__":
    main()
