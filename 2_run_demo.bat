@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run 1_install.bat first.
  pause
  exit /b 1
)
echo The demo opens in your browser. Keep this window open. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m streamlit run streamlit_app.py
pause
