"""Check that no forecast input can see the future.  Run:  python test_no_leakage.py

The meter and weather values after a chosen issue time are replaced with nonsense. If any
input, baseline or live flag at or before that time changes, information leaked.
"""
import numpy as np
import pandas as pd

import forecasting_experiments as fe
import improved_model as im


def sample():
    idx = pd.date_range("2016-01-01", periods=24 * 60, freq="h")
    rng = np.random.default_rng(0)
    y = pd.Series(500 + 100 * np.sin(np.arange(len(idx)) * 2 * np.pi / 24) + rng.normal(0, 5, len(idx)), idx)
    y.iloc[600:640] = 512.0                                  # a constant run that crosses the cut
    return y, pd.DataFrame({"airTemperature": rng.normal(10, 5, len(idx))}, idx)


def test_inputs_do_not_change_when_the_future_changes():
    y, w = sample()
    for cut in (602, 620, 900):
        y2, w2 = y.copy(), w.copy()
        y2.iloc[cut + 1:], w2.iloc[cut + 1:] = -9999.0, -9999.0
        for h in fe.HORIZONS:
            for treatment in ("raw", "screened"):
                a = fe.make_design(y, w, h, "calendar_weather_lags", treatment).iloc[:cut + 1]
                b = fe.make_design(y2, w2, h, "calendar_weather_lags", treatment).iloc[:cut + 1]
                pd.testing.assert_frame_equal(a, b)
            for name, s in fe.baselines(y, h).items():
                pd.testing.assert_series_equal(s.iloc[:cut + 1], fe.baselines(y2, h)[name].iloc[:cut + 1])


def test_lags_point_at_the_right_hour():
    y, w = sample()
    t = 700
    x1 = fe.make_design(y, w, 1, "calendar_weather_lags").iloc[t]
    x24 = fe.make_design(y, w, 24, "calendar_weather_lags").iloc[t]
    assert x1["lag_1h"] == y.iloc[t] and x1["lag_24h"] == y.iloc[t + 1 - 24] and x1["lag_168h"] == y.iloc[t + 1 - 168]
    assert x24["lag_24h"] == y.iloc[t] and x24["lag_48h"] == y.iloc[t - 24] and x24["lag_168h"] == y.iloc[t + 24 - 168]


def test_raw_is_really_raw():
    y, w = sample()
    assert fe.make_design(y, w, 1, "calendar_weather_lags", "raw")["lag_1h"].iloc[630] == 512.0
    assert np.isnan(fe.make_design(y, w, 1, "calendar_weather_lags", "screened")["lag_1h"].iloc[630])


def test_improved_inputs_do_not_change_when_the_future_changes():
    y, w = sample()
    for cut in (602, 620, 900):
        y2, w2 = y.copy(), w.copy()
        y2.iloc[cut + 1:], w2.iloc[cut + 1:] = -9999.0, -9999.0
        for h in fe.HORIZONS:
            a, b = (im.make_design(s, v, h, im.load_calendar()).iloc[:cut + 1] for s, v in ((y, w), (y2, w2)))
            pd.testing.assert_frame_equal(a, b)


def test_same_day_type_uses_friday_for_monday_and_skips_closed_days():
    idx = pd.date_range("2016-04-18", "2016-05-08 23:00", freq="h")
    y = pd.Series(np.arange(len(idx), dtype=float), idx)
    x = im.make_design(y, pd.DataFrame({"airTemperature": 0.0}, idx), 24, im.load_calendar())
    source = lambda target: y.index[int(x.lag_same_day_type[pd.Timestamp(target) - pd.Timedelta(hours=24)])]
    assert source("2016-04-25 10:00") == pd.Timestamp("2016-04-22 10:00")     # Monday takes Friday
    assert source("2016-05-02 10:00") == pd.Timestamp("2016-05-01 10:00")     # bank holiday Monday takes Sunday
    assert source("2016-05-03 10:00") == pd.Timestamp("2016-04-29 10:00")     # Tuesday after it takes Friday


def test_choices_cannot_see_the_test_year():
    assert max(end for _, end in im.FOLDS) <= fe.TRAIN_END
    seen = {}

    class Stop(Exception):
        pass

    def spy(workers, initializer, initargs):
        seen["last"] = max(initargs[0].index.max(), initargs[1].index.max())
        raise Stop

    idx = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
    original, im.ProcessPoolExecutor = im.ProcessPoolExecutor, spy
    try:
        im.choose(pd.Series(1.0, idx), pd.DataFrame({"airTemperature": 0.0}, idx), im.load_calendar(), 1)
    except Stop:
        pass
    finally:
        im.ProcessPoolExecutor = original
    assert seen["last"] < fe.TRAIN_END


def test_margin_covers_the_requested_share():
    scores = np.arange(1, 1001)
    assert 0.90 <= (scores <= im.conformal_margin(scores)).mean() <= 0.91


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)
