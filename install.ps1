# Installer for The Ai College on Windows. Run from the repository folder:
#   powershell -ExecutionPolicy Bypass -File .\install.ps1
# It checks Python and the required packages (numpy, pyyaml, cryptography, pillow), creates the local state folder, and can add a Start menu shortcut to ai-hub.cmd.
# It never sends data anywhere. Packages are installed only after you say yes.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Find-Python {
  foreach ($candidate in @(@('python'), @('py', '-3'))) {
    $exe = $candidate[0]
    if (Get-Command $exe -ErrorAction SilentlyContinue) {
      $args2 = @()
      if ($candidate.Count -gt 1) { $args2 = $candidate[1..($candidate.Count - 1)] }
      $ok = & $exe @args2 -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" 2>$null
      if ($LASTEXITCODE -eq 0) { return ,@($exe) + $args2 }
    }
  }
  return $null
}

$py = Find-Python
if (-not $py) {
  Write-Host 'Python 3.10 or newer was not found.'
  Write-Host 'Install it from https://www.python.org/downloads/ (tick "Add python.exe to PATH") and run this script again.'
  exit 1
}
$exe = $py[0]; $pyArgs = @($py | Select-Object -Skip 1)
Write-Host ("Python OK: " + (& $exe @pyArgs --version 2>&1))

$missing = @()
foreach ($pair in @(@('numpy','numpy'), @('yaml','pyyaml'), @('cryptography','cryptography'), @('PIL','pillow'))) {
  & $exe @pyArgs -c ("import " + $pair[0]) 2>$null
  if ($LASTEXITCODE -eq 0) { Write-Host ($pair[1] + ' OK') } else { $missing += $pair[1] }
}
if ($missing.Count -gt 0) {
  Write-Host ('Missing packages The Ai College needs: ' + ($missing -join ', '))
  $reply = Read-Host ("Install them now with 'python -m pip install --user " + ($missing -join ' ') + "'? [y/N]")
  if ($reply -match '^[Yy]$') {
    & $exe @pyArgs -m pip install --user @missing
  } else {
    Write-Host ('Skipped. Install them later with: python -m pip install --user ' + ($missing -join ' '))
  }
}

New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot '.aistudio') | Out-Null
Write-Host ("State folder ready: " + (Join-Path $PSScriptRoot '.aistudio') + " (keys, audit log and runs stay here)")

$reply = Read-Host 'Add an "AI Hub" shortcut to your Start menu? [y/N]'
if ($reply -match '^[Yy]$') {
  $startMenu = [Environment]::GetFolderPath('StartMenu')
  $shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $startMenu 'Programs\AI Hub.lnk'))
  $shortcut.TargetPath = (Join-Path $PSScriptRoot 'ai-hub.cmd')
  $shortcut.WorkingDirectory = $PSScriptRoot
  $shortcut.Description = 'The Ai College hub'
  $shortcut.Save()
  Write-Host 'Start menu shortcut added: AI Hub'
}

Write-Host ''
Write-Host 'Checking the setup:'
& (Join-Path $PSScriptRoot 'ai-hub.cmd') --check
if ($LASTEXITCODE -eq 0) {
  Write-Host ''
  Write-Host 'Ready. Start the hub with: .\ai-hub.cmd'
} else {
  Write-Host ''
  Write-Host 'Some checks failed (marked FIX above). Fix them, then run .\ai-hub.cmd --check again.'
  exit 2
}
