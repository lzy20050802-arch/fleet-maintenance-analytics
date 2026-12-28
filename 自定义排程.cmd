@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m streamlit run dashboard/planner.py --server.address 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 pause
