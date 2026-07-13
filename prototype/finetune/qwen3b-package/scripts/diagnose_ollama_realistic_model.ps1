# Diagnose Ollama invalid file magic for kyc-qwen25-3b-realistic
# Run from the KYCTraining_Qwen3B project folder.

$ErrorActionPreference = "Continue"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

$ModelName = "kyc-qwen25-3b-realistic"

Write-Host "============================================================================="
Write-Host "Diagnosing Ollama model: $ModelName"
Write-Host "Project root: $ProjectRoot"
Write-Host "============================================================================="

function Get-FileMagicText($Path) {
    if (-not (Test-Path $Path)) { return "MISSING" }
    try {
        $fs = [System.IO.File]::OpenRead($Path)
        try {
            $bytes = New-Object byte[] 4
            $read = $fs.Read($bytes, 0, 4)
            if ($read -lt 4) { return "TOO_SHORT" }
            return -join ($bytes | ForEach-Object { [char]$_ })
        }
        finally { $fs.Close() }
    }
    catch { return "ERROR: $($_.Exception.Message)" }
}

Write-Host ""
Write-Host "1) Ollama model list"
ollama list

Write-Host ""
Write-Host "2) Ollama Modelfile"
$modelfileText = $null
try {
    $modelfileText = ollama show $ModelName --modelfile 2>&1 | Out-String
    Write-Host $modelfileText
}
catch {
    Write-Host "Could not read Ollama Modelfile: $($_.Exception.Message)"
}

Write-Host ""
Write-Host "3) Checking Ollama FROM file/blob"
$fromPath = $null
if ($modelfileText) {
    $fromLine = ($modelfileText -split "`r?`n" | Where-Object { $_ -match '^FROM\s+' } | Select-Object -First 1)
    if ($fromLine) {
        $fromPath = $fromLine -replace '^FROM\s+', ''
        $fromPath = $fromPath.Trim().Trim('"')
        Write-Host "FROM path: $fromPath"
        if (Test-Path $fromPath) {
            $item = Get-Item $fromPath
            $magic = Get-FileMagicText $fromPath
            Write-Host "Size GB : $([math]::Round($item.Length / 1GB, 3))"
            Write-Host "Magic   : $magic"
            if ($magic -ne "GGUF") {
                Write-Host "RESULT  : BAD - this is not a valid GGUF blob. Ollama will throw invalid file magic." -ForegroundColor Red
            } else {
                Write-Host "RESULT  : OK - blob begins with GGUF." -ForegroundColor Green
            }
        } else {
            Write-Host "RESULT  : BAD - FROM path does not exist." -ForegroundColor Red
        }
    } else {
        Write-Host "No FROM line found."
    }
}

Write-Host ""
Write-Host "4) Checking local project GGUF files"
$ggufs = Get-ChildItem -Path ".\models" -Recurse -Filter "*.gguf" -ErrorAction SilentlyContinue | Sort-Object Length -Descending
if (-not $ggufs -or $ggufs.Count -eq 0) {
    Write-Host "No .gguf files found under .\models" -ForegroundColor Yellow
} else {
    foreach ($g in $ggufs) {
        $magic = Get-FileMagicText $g.FullName
        $ok = if ($magic -eq "GGUF") { "OK" } else { "BAD" }
        Write-Host "$ok | $([math]::Round($g.Length / 1GB, 3)) GB | $magic | $($g.FullName)"
    }
}

Write-Host ""
Write-Host "Done. If the Ollama FROM blob is BAD but a local project GGUF is OK, run:"
Write-Host ".\scripts\recreate_ollama_realistic_from_valid_gguf.ps1"
Write-Host "If no local GGUF is OK, the HF-to-GGUF conversion must be rerun cleanly."
