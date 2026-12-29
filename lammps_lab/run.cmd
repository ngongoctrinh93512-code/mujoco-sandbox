@echo off
cd /d "%~dp0"
"..\.venv_dem\Scripts\python.exe" run_tests.py
if errorlevel 1 (
 echo FAILED
 pause
 exit /b 1
)
echo Results saved in local\results.json
pause
