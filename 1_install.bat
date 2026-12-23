@echo off
rem Creates a private Python environment in .venv and installs everything the project needs.
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (where python >nul 2>nul && set "PY=python")
if not defined PY goto nopython
%PY% --version || goto nopython
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
if not exist ".venv\Scripts\python.exe" goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
echo.
echo Installation finished. Now double-click 2_run_demo.bat
pause
exit /b 0
:nopython
echo Python was not found. Install it from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" in the installer. Then run this file again.
pause
exit /b 1
:failed
echo Installation failed. Read the error text above. The README has a manual install option.
pause
exit /b 1
