# MLFoES-Machine-Learning-Forecasting-of-Electricity-Consumption-

Forecasting the hourly electricity use of a university building, 1 hour and 24 hours ahead, with machine learning.

The case building is `Robin_education_Leslie`, a college laboratory of about 13,000 m² in the public Building Data Genome Project 2 (BDG2) dataset. The models are trained on 2016 and tested on 2017.

![24-hour-ahead forecasts for one week in July 2017](reports/robin_education_leslie/fig_forecast_week.png)

## Results

These are the results of the first version. An improved version has 14% lower error 24 hours ahead and no gain 1 hour ahead. **[IMPROVEMENTS.md](IMPROVEMENTS.md) explains what changed**, and it includes a stronger simple rule that beats the first version 24 hours ahead.

Average error (MAE) on 8,277 test hours from 2017:

| Forecast | Simple baseline | Gradient boosting | Error reduction (95% interval) |
|---|---|---|---|
| 1 hour ahead | 33.3 kWh (last value) | 16.4 kWh | 51% (46 to 55%) |
| 24 hours ahead | 49.8 kWh (same hour yesterday) | 32.7 kWh | 34% (28 to 40%) |

Things to know when reading these numbers:

- **Repeated readings.** In 2,349 of 17,544 hours the meter repeats one identical value for at least 6 hours. Many other meters on the same site do this at the same time, so it is probably a logging problem. These hours are left out of the scores above. Scores on all hours are in `experiment_metrics.csv`.
- **Weather helps very little** once past electricity use is an input.
- **Other buildings.** The same method was run on one building from each of seven sites. Its average error was lower than the simple baselines tested then in all seven, but the 24-hour gain for `Peacock_education_Karyn` is too small to be sure of.

## Run the demo website on Windows

The demo reads saved results, so it does not need the dataset.

1. Install Python from https://www.python.org/downloads/ and tick **Add python.exe to PATH**.
2. On this page choose **Code**, then **Download ZIP**, and extract the ZIP.
3. Double-click `1_install.bat`. It installs the Python packages into this folder only.
4. Double-click `2_run_demo.bat`. The demo opens in the browser.

On any system, you can use a terminal in this folder instead:

    python -m pip install -r requirements.txt
    python -m streamlit run streamlit_app.py

## Run the tests

    python test_no_leakage.py

The tests replace all future readings with nonsense values and check that the model inputs do not change. This shows that the inputs do not use information from the future.

## Repeat the experiments

This step needs the dataset, which is not stored here because its main file (about 175 MB) is over GitHub's 100 MB limit.

1. Install [Git](https://git-scm.com/downloads) and [Git LFS](https://git-lfs.com/). The dataset keeps its large files in Git LFS.
2. In a terminal in this folder, run:

       git lfs install
       git clone https://github.com/buds-lab/building-data-genome-project-2

3. Check that `building-data-genome-project-2/data/meters/cleaned/electricity_cleaned.csv` is about 175 MB. If it is under 1 KB, the real file was not downloaded: run `git lfs pull` inside `building-data-genome-project-2`.
4. On Windows, double-click `3_repeat_experiments.bat`. On any system you can run these in order:

       python forecasting_experiments.py
       python explore_data.py
       python campus_experiment.py
       python improved_model.py
       python more_buildings.py
       python improved_figures.py

The scripts overwrite the files in `reports/`.

## Files

| File | What it does |
|---|---|
| `forecasting_experiments.py` | Main program. Loads the data, builds the inputs, trains the models and compares them with simple baselines |
| `campus_experiment.py` | Runs the same method on one building from each of seven sites |
| `explore_data.py` | Draws the figures and checks for repeated readings across the site |
| `improved_model.py` | Tunes the model on 2016, adds the UCL calendar, gives a range for each forecast |
| `more_buildings.py` | Runs the improved method on 31 buildings from seven sites |
| `improved_figures.py` | Draws the figures of the improved model |
| `ucl_calendar.csv` | UCL closing days and term dates, with the source of each |
| `test_no_leakage.py` | Tests that no input uses future values and that 2017 is not used to choose settings |
| `streamlit_app.py` | The demo website. It shows the saved results and does not train anything |
| `reports/` | Saved results and figures |
| `requirements.txt` | The Python packages the project needs |

## Data source

Building Data Genome Project 2: https://github.com/buds-lab/building-data-genome-project-2. The [Zenodo release](https://zenodo.org/record/3887306) is listed under CC BY 4.0. The files in `reports/` contain readings and results derived from this dataset.

Miller, C. et al. (2020). The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition. *Scientific Data*, 7, 368. https://doi.org/10.1038/s41597-020-00712-x
