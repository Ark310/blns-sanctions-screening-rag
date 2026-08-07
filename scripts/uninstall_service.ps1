# Remove the BLNS Adjudication Engine scheduled task.
# Run from an ELEVATED PowerShell:
#   powershell -ExecutionPolicy Bypass -File scripts\uninstall_service.ps1
$ErrorActionPreference = "Stop"
$TaskName = "BLNS Adjudication Engine"

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if (-not $existing) {
    Write-Host "No scheduled task named '$TaskName' found. Nothing to do."
    return
}

try { Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue } catch { }
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
Write-Host "Removed scheduled task '$TaskName'."
