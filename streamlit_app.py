"""Demo of the Robin_education_Leslie forecasting results.

Start it with  2_run_demo.bat  (Windows) or  streamlit run streamlit_app.py
It only reads the saved CSV files in reports/, so it does not need the BDG2 dataset.
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent / "reports"
OUT, CAMPUS = ROOT / "robin_education_leslie", ROOT / "campus" / "campus_results.csv"
IMPROVED = ROOT / "improved"
INK, TEAL, GREY, AMBER = "#1F2D3A", "#0B7A75", "#9AA5B1", "#D9822B"
MODEL = "boosting|calendar_weather_lags|screened"
LABELS = {"last_value": "Baseline: last value", "same_hour_yesterday": "Baseline: same hour yesterday",
          "same_hour_last_week": "Baseline: same hour last week", "ridge": "Ridge regression",
          "boosting": "Gradient boosting"}
FEATURES = {"calendar": "calendar", "calendar_weather": "calendar + weather", "calendar_lags": "calendar + past load",
            "calendar_weather_lags": "calendar + weather + past load"}

st.set_page_config(page_title="University building electricity forecast", layout="wide")
st.title("Electricity forecasting for a university building")
st.caption("BDG2 building Robin_education_Leslie, University College London site. Trained on 2016, tested on 2017.")

needed = [OUT / f for f in ("experiment_predictions.csv", "experiment_metrics.csv", "freeze_events.csv",
                            "site_constant_meters.csv")]
missing = [p.name for p in needed if not p.exists()]
if missing:
    st.error("Missing result files: " + ", ".join(missing)
             + ". Run forecasting_experiments.py and then explore_data.py first.")
    st.stop()


@st.cache_data
def read(path: str, dates: tuple = ()) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=list(dates))


predictions = read(str(needed[0]), ("issue_time", "target_time"))
metrics = read(str(needed[1]))
events = read(str(needed[2]), ("start", "end"))
site = read(str(needed[3]), ("timestamp",))

tab_forecast, tab_improved, tab_results, tab_quality, tab_campus = st.tabs(
    ["Forecast", "Improved model", "Model comparison", "Data quality", "Other universities"])

with tab_forecast:
    a, b, c = st.columns(3)
    horizon = a.selectbox("Forecast horizon", [24, 1], format_func=lambda h: f"{h} hour{'s' if h > 1 else ''} ahead")
    start = pd.Timestamp(b.date_input("First day", pd.Timestamp("2017-07-17"),
                                      min_value=pd.Timestamp("2017-01-01"), max_value=pd.Timestamp("2017-12-31")))
    days = c.slider("Days shown", 1, 28, 7)
    base = "last_value" if horizon == 1 else "same_hour_yesterday"
    view = predictions[predictions.horizon_hours.eq(horizon) & predictions.target_time.ge(start)
                       & predictions.target_time.lt(start + pd.Timedelta(days=days))]
    genuine_hours = view[~view.flagged]             # constant runs are not scored
    mae = lambda column: (genuine_hours[column] - genuine_hours.actual_kWh).abs().mean()
    text = lambda value, unit: "no genuine hours" if genuine_hours.empty else f"{value:.{1 if unit == ' kWh' else 0}f}{unit}"
    m1, m2, m3 = st.columns(3)
    m1.metric("Model error (MAE)", text(mae(MODEL), " kWh"))
    m2.metric(LABELS[base] + " (MAE)", text(mae(base), " kWh"))
    m3.metric("Error reduction in this window", text(100 * (1 - mae(MODEL) / mae(base)), "%"))
    st.line_chart(view.rename(columns={"actual_kWh": "Actual", MODEL: "Gradient boosting", base: LABELS[base]})
                  .set_index("target_time")[["Actual", "Gradient boosting", LABELS[base]]],
                  color=[INK, TEAL, GREY], height=380, y_label="kWh per hour", x_label="")
    if view.flagged.any():
        st.warning(f"{int(view.flagged.sum())} hours in this window are inside a constant run, so the "
                   "\"actual\" values there are probably not real measurements.")

with tab_improved:
    if (IMPROVED / "predictions_2017.csv").exists():
        st.write("Settings tuned on 2016, UCL closing days and term dates added, and a 90% range for each forecast: "
                 "about 9 of 10 real values should fall inside it.")
        a, b, c = st.columns(3)
        h2 = a.selectbox("Forecast horizon", [24, 1], key="improved_horizon",
                         format_func=lambda h: f"{h} hour{'s' if h > 1 else ''} ahead")
        first = pd.Timestamp(b.date_input("First day", pd.Timestamp("2017-08-24"), key="improved_day",
                                          min_value=pd.Timestamp("2017-01-01"), max_value=pd.Timestamp("2017-12-31")))
        n = c.slider("Days shown", 1, 28, 7, key="improved_days")
        p = read(str(IMPROVED / "predictions_2017.csv"), ("target_time",))
        p = p[p.horizon_hours.eq(h2) & p.target_time.ge(first) & p.target_time.lt(first + pd.Timedelta(days=n))]
        good = p[p.real]
        error = lambda column: "no genuine hours" if good.empty else f"{(good[column] - good.actual_kWh).abs().mean():.1f} kWh"
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Improved model (MAE)", error("tuned_calendar"))
        m2.metric("First version (MAE)", error("first_version"))
        m3.metric("Rule: last similar day (MAE)", error("same_hour_same_day_type"))
        m4.metric("Real values inside the range", "no genuine hours" if good.empty else
                  f"{100 * good.actual_kWh.between(good.low, good.high).mean():.0f}%")
        x = alt.X("target_time:T", title="")
        y_axis = alt.Y("low:Q", title="kWh per hour", scale=alt.Scale(zero=False))
        lines = p.rename(columns={"actual_kWh": "Actual", "tuned_calendar": "Improved model"}).melt(
            "target_time", ["Actual", "Improved model"], "Line", "kWh")
        st.altair_chart(alt.layer(
            alt.Chart(p).mark_area(color=TEAL, opacity=0.2).encode(x, y_axis, alt.Y2("high:Q")),
            alt.Chart(lines).mark_line().encode(x, alt.Y("kWh:Q"), alt.Color("Line:N", title=None,
                scale=alt.Scale(domain=["Actual", "Improved model"], range=[INK, TEAL]), legend=alt.Legend(orient="top")),
                tooltip=["target_time:T", "Line:N", alt.Tooltip("kWh:Q", format=".0f")])).properties(height=380),
            width="stretch")
        st.subheader("What the model relies on")
        st.image(str(IMPROVED / "fig_importance.png"))
        st.subheader("Other buildings")
        st.image(str(IMPROVED / "fig_more_buildings.png"), width=800)
    else:
        st.info("Run improved_model.py, more_buildings.py and improved_figures.py to create this page.")

with tab_results:
    genuine = st.toggle("Score only genuine hours (leave out constant runs)", value=True)
    table = metrics[metrics.scored_on.eq("genuine" if genuine else "all")].copy()
    table["Model"] = table.model.map(LABELS)
    table["Inputs"] = table.features.map(FEATURES).fillna("-")
    table["Training data"] = table.training.fillna("-")
    for h in (1, 24):
        st.subheader(f"{h} hour{'s' if h > 1 else ''} ahead")
        st.dataframe(table[table.horizon_hours.eq(h)].sort_values("MAE_kWh")
                     [["Model", "Inputs", "Training data", "MAE_kWh", "RMSE_kWh", "sMAPE_pct", "n_test"]].round(2),
                     hide_index=True, width="stretch")

with tab_quality:
    st.write("The meter repeats one identical value for long periods. Other meters on the same site do so at the "
             "same time, which points to a shared logging or data-filling problem and not to one broken meter.")
    st.area_chart(site.set_index("timestamp").resample("D").max(), color=AMBER, height=280,
                  y_label="Meters in a constant run (of 52)", x_label="")
    st.dataframe(events, hide_index=True, width="stretch")

with tab_campus:
    if CAMPUS.exists():
        st.write("The same method, unchanged, on one similar-sized university building per BDG2 site. "
                 "Errors are a percentage of the building's mean load.")
        t = read(str(CAMPUS))
        for h in (1, 24):
            st.subheader(f"{h} hour{'s' if h > 1 else ''} ahead")
            st.dataframe(t[t.horizon_hours.eq(h)][["building_id", "sub_primaryspaceusage", "sqm", "baseline_nMAE_pct",
                         "model_nMAE_pct", "improvement_pct", "ci95_low", "ci95_high"]].round(1),
                         hide_index=True, width="stretch")
    else:
        st.info("Run campus_experiment.py to create this table.")
