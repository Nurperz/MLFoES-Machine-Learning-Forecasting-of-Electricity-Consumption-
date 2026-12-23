# What changed in the improved model

All choices were made on 2016. The year 2017 was used only to score them. The results of the first version in `reports/robin_education_leslie/` and `reports/campus/` are unchanged. New results are in `reports/improved/`.

## Results for the case building

Average error (MAE) on 8,277 real hours of 2017:

| Forecast | 1 hour ahead | 24 hours ahead |
|---|---|---|
| Last value | 33.3 kWh | not used |
| Same hour yesterday | 49.8 kWh | 49.8 kWh |
| **Same hour, last day of the same type** (new simple rule) | 30.1 kWh | **30.1 kWh** |
| First version of the model | **16.4 kWh** | 32.7 kWh |
| Tuned settings only | 16.8 kWh | 31.9 kWh |
| Tuned settings + calendar (final) | 16.8 kWh (no calendar inputs chosen) | **28.1 kWh** |

![Errors of the versions, 24 hours ahead](reports/improved/fig_versions.png)

- **24 hours ahead:** the final model has 14% lower error than the first version (95% interval 10 to 18%).
- **1 hour ahead:** no improvement. The tuned model is 2% worse, and the interval (6% worse to 1% better) includes zero.
- **The first version was beaten by a simple rule.** Repeating the same hour of the last similar day gives 30.1 kWh, and the first version gave 32.7 kWh. The final model has 6% lower error than this rule (interval 2 to 11%). That is the fair number to quote for 24 hours. The 44% against "same hour yesterday" is true, but that rule is easy to beat.

## 1. Tuning

*Tuning* means trying different model settings, such as the number and size of the trees.

2016 was split by time into four periods. For each period, the model learned only from earlier months of 2016:

| Learns from | Checked on |
|---|---|
| January to April | May, June |
| January to June | July, August |
| January to August | September, October |
| January to October | November, December |

The first settings and 40 random alternatives were compared, separately for each horizon. The one with the lowest average error won. The winners are in `chosen_settings.json`, and all 41 results are in `tuning_2016.csv`.

**Tuning gave no clear gain in 2017.** On 2016 the winner looked 10% better for 24 hours and 6% better for 1 hour. On 2017 the changes were 2% better and 2% worse, and both intervals include zero. When you pick the best of 41, part of its lead is luck. That is why a separate test year is needed.

## 2. Holidays and term dates

Four kinds of calendar inputs were compared on the same four periods of 2016:

| Added input | Error 24 hours ahead, 2016 periods |
|---|---|
| None | 32.5 kWh |
| Closing days | 32.3 kWh |
| Term dates | 32.5 kWh |
| Load on the last day of the same type | 28.9 kWh |
| All of them | **28.4 kWh** |

The most useful input is the load at the same hour on the last day of the same type. There are two types: working days, and days off (weekends and closing days). Before this, the 24-hour model for a Monday saw Sunday's low load as its latest day. Now it also sees Friday.

For 1 hour ahead, none of these inputs lowered the 2016 error, so none was added. The reading from one hour ago already shows whether the building is busy.

Where the 24-hour gain comes from (2017 errors, first version to final model):

| Kind of day | First version | Final model |
|---|---|---|
| Closing days | 41.5 kWh | 24.1 kWh |
| First working day after a break | 39.4 kWh | 31.9 kWh |
| Weekends | 27.9 kWh | 25.6 kWh |
| Other working days | 32.4 kWh | 28.9 kWh |

**Where the dates come from.** `ucl_calendar.csv` lists every date, its source and whether it was published or inferred. No published page was found for two items:

- *Easter closing days in 2017.* The file uses Good Friday to the Wednesday after Easter Monday, because UCL was closed on those days in both 2016 and 2018.
- *Term dates for 2016-17.* The file uses the same week pattern as 2015-16 and 2017-18.

If all inferred dates are removed, the 2017 error stays at 28.1 kWh, so the result does not depend on them. If the model knows only weekends and no UCL dates, the error is 29.7 kWh.

## 3. A range for each forecast

The final model gives a 90% range: about 9 of 10 real values should fall inside it. The width comes from the errors in the four 2016 periods. This method is called *conformal prediction*.

| Horizon | Range | Real values inside it in 2017 |
|---|---|---|
| 1 hour | forecast ± 37 kWh | 90.0% |
| 24 hours | forecast ± 59 kWh | 89.4% |

![Forecast with its range around a bank holiday](reports/improved/fig_range.png)

**Weakness:** the width is the same at every hour. For 24 hours ahead, the range holds 94 to 97% of values between 01:00 and 08:00 but only 78 to 79% at 15:00 and 16:00. It is too wide at night and too narrow in the afternoon. By month, the share goes from 81% in January to 98% in February.

A second method with a changing width was also tested. On 2016 the two were almost equal, and the fixed one was slightly better, so the rule chose it. On 2017 the changing one scored better. The choice was not changed afterwards, because that would mean choosing on the test year.

## 4. What the model relies on

Each group of inputs was shuffled in the 2017 data. The more the error grows, the more the model needs that group.

![Importance of the input groups](reports/improved/fig_importance.png)

Past electricity use matters far more than anything else. Weather adds about 1 kWh. The calendar bars look small because the last-similar-day input counts as past use, although it needs the calendar to work. This test shows what the model uses. It does not show what causes electricity use.

## 5. More buildings

The method was run on 31 university buildings at seven sites, up to five per site, with the settings tuned on the case building. The buildings were chosen by type, data completeness and floor area, before any errors were seen. "Better" and "worse" mean that the whole 95% interval is on that side of zero.

| Final model compared with | Better | Not clear | Worse |
|---|---|---|---|
| Best simple rule, 1 hour | 29 | 1 | 1 |
| Best simple rule, 24 hours | 20 | 8 | 3 |
| First version, 1 hour | 16 | 13 | 2 |
| First version, 24 hours | 28 | 2 | 1 |

![Improvement on other buildings](reports/improved/fig_more_buildings.png)

**Where it fails.** All three clear failures at 24 hours are at the Moose site.

- `Moose_education_Maria`: in June 2017 the meter changed from a daily pattern between about 350 and 950 kWh to an almost flat line near 950. The model learned the old pattern, and its error is three times that of the simple rule.
- `Moose_education_Lori` and `Moose_education_Marlon`: the model is about 14% worse than the best simple rule. The cause was not studied.

A practical next step is to retrain the model every month, so that it can follow such changes. This has not been tested.

## Limits

- The 2017 results of the first version were already known when this work was planned. The idea to add holidays came partly from seeing larger errors on Mondays. The choices were made on 2016, but 2017 is not a completely fresh test. The 30 other buildings are a useful second check, though seven of the 31 were also in the first campus test.
- There is only one training year. The model has seen one Christmas closing. The Easter 2016 closing falls inside a period of repeated readings, so it could not learn from it.
- Closing days of the other universities are not in the dataset. There, only weekends count as days off.
- The case building was not picked at random, so its numbers should not be presented as typical.

## Questions a committee may ask

**Why not tune on 2017?** Then 2017 would help choose the model, and its error would look better than it would be on new data.

**Why four periods and not random hours?** Neighbouring hours are very similar. With random hours the model would be checked on hours next to the ones it learned from, and the error would look too low.

**Why did tuning not help?** The first settings were already reasonable, and one year of data is too little to separate close settings. The new input helped more than new settings.

**Does knowing the holidays mean looking into the future?** No. Closing days are announced months ahead. The tests check that no input uses future meter or weather readings.

**What does the 90% range mean?** Over many hours, about 90% of real values fall inside it. It is not a promise for one particular hour.

## Run it again

    python improved_model.py
    python more_buildings.py
    python improved_figures.py

The first command takes about four minutes. Add `--skip-tuning` to reuse the saved settings.

## Sources for the calendar

- [UCL Economics handbook 2015-16](https://studylib.net/doc/12304648/ucl-department-of-economics-affiliate-student-undergradua...): terms, Christmas and Easter closing
- [UCL Christmas closing 2016-17](https://www.ucl.ac.uk/news/2016/dec/ucl-christmas-and-new-year-closure-2016-2017) and [2017-18](https://www.ucl.ac.uk/news/2017/dec/ucl-christmas-and-new-year-closure-2017-2018)
- [UCL Easter closing 2018](https://www.ucl.ac.uk/news/2018/mar/ucl-easter-closure-2018), used to infer Easter 2017
- [UCL Physiology and Pharmacology handbook 2017-18](https://www.ucl.ac.uk/life-sciences/sites/life_sciences/files/study-undergraduate-physiology-pharmacology-ibsc-handbook-17-18.pdf): terms
