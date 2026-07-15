# Add a Windows Firewall inbound rule so the BLNS API is reachable on the
# LOCAL SUBNET only (never the internet). Run once, as Administrator.
# Removes any prior rule of the same name first (idempotent).
$ErrorActionPreference = "Stop"
$port = if ($env:BLNS_PORT) { $env:BLNS_PORT } else { "8000" }
$ruleName = "BLNS API (LAN only) TCP $port"
Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Action Allow `
    -Protocol TCP -LocalPort $port -RemoteAddress LocalSubnet -Profile Any
Write-Host "Firewall rule '$ruleName' added: inbound TCP $port allowed from LocalSubnet only."
Write-Host "Remember to set BLNS_HOST to this machine's LAN IP (or 0.0.0.0) in .env for LAN access."
