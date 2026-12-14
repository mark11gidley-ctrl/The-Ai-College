# Build ai-hub.exe on your own Windows machine. Run from the repository folder:
#   powershell -ExecutionPolicy Bypass -File .\scripts\build_exe.ps1
# Needs Python 3.10+. Installs the app's packages and pyinstaller for your user only after you say yes.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $PSScriptRoot '..')
$reply = Read-Host 'Install the required packages and pyinstaller with pip (user install)? [y/N]'
if ($reply -match '^[Yy]$') { python -m pip install --user -r requirements.lock pyinstaller }
python -m PyInstaller --onefile --name ai-hub --noconfirm --clean --paths . --collect-submodules aistudio --hidden-import numpy scripts/ai_hub_exe.py
if ($LASTEXITCODE -ne 0) { throw 'build failed' }
Write-Host 'Built: dist\ai-hub.exe  (double-click it to start the hub)'
