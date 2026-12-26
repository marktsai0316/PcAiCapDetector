@echo off
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
%PY% -m pcaicap --html report.html %*
if errorlevel 1 (
  echo Python 3.8 or newer is required: https://www.python.org/downloads/
) else (
  start "" report.html
)
pause
