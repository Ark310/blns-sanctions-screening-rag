# Install the BLNS adjudication engine as a localhost-only Windows service using
# Task Scheduler (no third-party tools needed). The task:
#   * runs at system startup, whether or not anyone is logged on
#   * runs as SYSTEM (so it survives logoff/reboot)
#   * binds 127.0.0.1:8000 only (see service_run.ps1 -- LAN exposure is the bridge's job)
#   * auto-restarts if the process dies
#
# Run this from an ELEVATED PowerShell (Run as Administrator):
#   powershell -ExecutionPolicy Bypass -File scripts\install_service.ps1
#
# Manage afterwards:
#   Start-ScheduledTask  -TaskName "BLNS Adjudication Engine"
#   Stop-ScheduledTask   -TaskName "BLNS Adjudication Engine"
#   Get-ScheduledTask    -TaskName "BLNS Adjudication Engine"
# Uninstall:  scripts\uninstall_service.ps1
$ErrorActionPreference = "Stop"

$TaskName    = "BLNS Adjudication Engine"
$projectRoot = Split-Path $PSScriptRoot -Parent
$runner      = Join-Path $projectRoot "scripts\service_run.ps1"

if (-not (Test-Path (Join-Path $projectRoot ".venv\Scripts\python.exe"))) {
    throw "No .venv found at $projectRoot\.venv -- create the venv and install deps before installing the service."
}

# Fail early if not elevated (registering a SYSTEM startup task requires admin).
$isAdmin = ([Security.Principal.WindowsPrincipal] `
    [Security.Principal.WindowsIdentity]::GetCurrent()
    ).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    throw "Please run this script from an elevated PowerShell (Run as Administrator)."
}

$psExe  = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$action = New-ScheduledTaskAction -Execute $psExe `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$runner`""

$trigger = New-ScheduledTaskTrigger -AtStartup

# Run as SYSTEM, highest privileges, no interactive session needed.
$principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" `
    -LogonType ServiceAccount -RunLevel Highest

# Keep it running: no time limit, restart on failure, start even on battery.
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings `
    -Description "Local, offline BLNS watchlist-alert adjudication engine (FastAPI/uvicorn) bound to 127.0.0.1 only. Fronted by the .NET ApiBridge." `
    -Force | Out-Null

Write-Host "Registered scheduled task '$TaskName' (runs at startup as SYSTEM, 127.0.0.1:8000)."
Write-Host "Starting it now..."
Start-ScheduledTask -TaskName $TaskName
Start-Sleep -Seconds 8

$ok = $false
try {
    $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 10
    if ($resp.status -eq "ok") { $ok = $true; Write-Host "Health check OK: corpus_count=$($resp.corpus_count)" }
} catch { }

if (-not $ok) {
    Write-Warning "Service started but /health did not respond yet. It may still be warming up."
    Write-Warning "Check logs at: $(Join-Path $projectRoot 'logs\service.log')"
} else {
    Write-Host "BLNS engine is up and serving on http://127.0.0.1:8000"
}
