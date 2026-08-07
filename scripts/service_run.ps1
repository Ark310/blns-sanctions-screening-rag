# Entry point the Windows service (scheduled task) runs to host the BLNS engine.
# ROLE: localhost-only backend. The .NET ApiBridge is the only thing that talks to
# it; other machines never reach this directly. So we HARD-PIN 127.0.0.1 here and
# deliberately ignore BLNS_HOST from .env -- the service must never bind the LAN.
# Output is appended to logs/service.log (no request bodies are logged by the app).
$ErrorActionPreference = "Stop"
$projectRoot = Split-Path $PSScriptRoot -Parent
$venvPy = Join-Path $projectRoot ".venv\Scripts\python.exe"
$port   = if ($env:BLNS_PORT) { $env:BLNS_PORT } else { "8000" }

$logDir = Join-Path $projectRoot "logs"
if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir | Out-Null }
$logFile = Join-Path $logDir "service.log"

Push-Location $projectRoot
try {
    "==== BLNS engine service starting $(Get-Date -Format o) on 127.0.0.1:$port ====" |
        Out-File -FilePath $logFile -Append -Encoding utf8
    # IMPORTANT: uvicorn writes its normal logs to STDERR. With redirection active,
    # ErrorActionPreference="Stop" would treat that stderr as a fatal NativeCommandError
    # and kill the server on its first log line. Switch to Continue so the server runs
    # and its logs are simply appended to the file.
    $ErrorActionPreference = "Continue"
    # Bind loopback only. Append stdout+stderr to the log.
    & $venvPy -m uvicorn app.api:app --host 127.0.0.1 --port $port --no-access-log *>> $logFile
}
finally {
    Pop-Location
}
