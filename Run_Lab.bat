@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto fail
)
if not exist ".venv\installed.flag" (
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
  echo Ready > .venv\installed.flag
)
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python 3.12, internet connection and the error above.
pause
