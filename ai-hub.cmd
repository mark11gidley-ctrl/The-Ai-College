@echo off
rem Launch The Ai College hub on Windows: setup check, Studio UI on localhost, and browser app links.
rem Usage: ai-hub.cmd [--no-browser] [--check] [--port N] [--studio-port N]
rem Each candidate is tested for Python 3.10+ first, so the Microsoft Store stub (which is not Python) is skipped.
setlocal
cd /d "%~dp0"
set "PYCHECK=import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)"
if defined PYTHON (
  "%PYTHON%" -c "%PYCHECK%" >nul 2>nul && ("%PYTHON%" -m aistudio hub %* & exit /b %ERRORLEVEL%)
  echo PYTHON is set but is not Python 3.10 or newer: %PYTHON%
  exit /b 1
)
python -c "%PYCHECK%" >nul 2>nul && (python -m aistudio hub %* & exit /b %ERRORLEVEL%)
py -3 -c "%PYCHECK%" >nul 2>nul && (py -3 -m aistudio hub %* & exit /b %ERRORLEVEL%)
echo Python 3.10 or newer was not found. Run install.ps1 first, or install Python from https://www.python.org/downloads/
exit /b 1
