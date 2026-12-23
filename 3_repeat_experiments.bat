@echo off
rem Repeats every experiment. Needs the BDG2 dataset. Not needed for the demo.
cd /d "%~dp0"
set "DATA=building-data-genome-project-2\data"
if not exist "%DATA%\metadata\metadata.csv" set "DATA=..\building-data-genome-project-2\data"
if not exist "%DATA%\metadata\metadata.csv" goto nodata
if not exist ".venv\Scripts\python.exe" goto noenv
set "PYTHON=.venv\Scripts\python.exe"
"%PYTHON%" test_no_leakage.py || goto failed
"%PYTHON%" forecasting_experiments.py --data-dir "%DATA%" || goto failed
"%PYTHON%" explore_data.py --data-dir "%DATA%" || goto failed
"%PYTHON%" campus_experiment.py --data-dir "%DATA%" || goto failed
"%PYTHON%" improved_model.py --data-dir "%DATA%" || goto failed
"%PYTHON%" more_buildings.py --data-dir "%DATA%" || goto failed
"%PYTHON%" improved_figures.py || goto failed
echo All results are updated.
pause
exit /b 0
:nodata
echo Dataset not found. The README section "Repeat the experiments" says where to put it.
pause
exit /b 1
:noenv
echo Run 1_install.bat first.
pause
exit /b 1
:failed
echo Something failed. Read the error text above.
pause
exit /b 1
