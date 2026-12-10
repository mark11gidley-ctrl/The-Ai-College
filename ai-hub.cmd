@echo off
rem Launch The Ai College hub on Windows: setup check, Studio UI on localhost, and browser app links.
rem Usage: ai-hub.cmd [--no-browser] [--check] [--port N] [--studio-port N]
setlocal
cd /d "%~dp0"
if defined PYTHON (
  "%PYTHON%" -m aistudio hub %*
  exit /b %ERRORLEVEL%
)
where python >nul 2>nul && (python -m aistudio hub %* & exit /b %ERRORLEVEL%)
where py >nul 2>nul && (py -3 -m aistudio hub %* & exit /b %ERRORLEVEL%)
echo Python 3.10 or newer was not found. Run install.ps1 first, or install Python from https://www.python.org/downloads/
exit /b 1
