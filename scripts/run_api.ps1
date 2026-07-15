# Launch the BLNS adjudication API (LAN-only). Host/port come from .env
# (BLNS_HOST / BLNS_PORT); default 127.0.0.1:8000 (localhost only).
# To expose on the LAN, set BLNS_HOST to the machine's LAN IP (or 0.0.0.0)
# in .env AND run scripts/setup_firewall.ps1 once.
$ErrorActionPreference = "Stop"
$venvPy = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
$blnsHost = if ($env:BLNS_HOST) { $env:BLNS_HOST } else { "127.0.0.1" }
$blnsPort = if ($env:BLNS_PORT) { $env:BLNS_PORT } else { "8000" }
Write-Host "Starting BLNS API on http://$blnsHost`:$blnsPort  (Swagger at /docs)"
& $venvPy -m uvicorn app.api:app --host $blnsHost --port $blnsPort --no-access-log
