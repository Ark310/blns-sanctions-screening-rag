# Recreate kyc-qwen25-3b-realistic from a valid local GGUF file.
# This does NOT reconvert. It only removes the broken Ollama entry and recreates it from a GGUF whose header is valid.
# Run from the KYCTraining_Qwen3B project folder.

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

$ModelName = "kyc-qwen25-3b-realistic"
$ModelfilePath = Join-Path $ProjectRoot "Modelfile.kyc-qwen25-3b-realistic.fixed"

function Get-FileMagicText($Path) {
    if (-not (Test-Path $Path)) { return "MISSING" }
    $fs = [System.IO.File]::OpenRead($Path)
    try {
        $bytes = New-Object byte[] 4
        $read = $fs.Read($bytes, 0, 4)
        if ($read -lt 4) { return "TOO_SHORT" }
        return -join ($bytes | ForEach-Object { [char]$_ })
    }
    finally { $fs.Close() }
}

Write-Host "============================================================================="
Write-Host "Recreating Ollama model from valid GGUF"
Write-Host "Project root: $ProjectRoot"
Write-Host "Model name  : $ModelName"
Write-Host "============================================================================="

$ggufs = Get-ChildItem -Path ".\models" -Recurse -Filter "*.gguf" -ErrorAction SilentlyContinue | Sort-Object Length -Descending
$valid = @()
foreach ($g in $ggufs) {
    $magic = Get-FileMagicText $g.FullName
    if ($magic -eq "GGUF") { $valid += $g }
}

if ($valid.Count -eq 0) {
    Write-Host "No valid GGUF files found under .\models." -ForegroundColor Red
    Write-Host "This means the previous conversion file is missing or corrupted. Do not recreate the Ollama model yet."
    Write-Host "Run .\scripts\diagnose_ollama_realistic_model.ps1 and send the output."
    exit 1
}

$Gguf = $valid[0].FullName
Write-Host "Using GGUF: $Gguf"
Write-Host "Size GB   : $([math]::Round((Get-Item $Gguf).Length / 1GB, 3))"

$modelfile = @"
FROM "$Gguf"

TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}"""

SYSTEM """
You are a KYC compliance assistant for a financial institution.
You evaluate sanction list matches from the SCREENING_RESULTS screening system.
Always respond in exactly this format:
VERDICT: [True Hit / False Positive / Needs Review]
CONFIDENCE: [High / Medium / Low]
REASON: [2-3 sentence explanation]
SUMMARY: [One professional paragraph suitable for a compliance report]
"""

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
PARAMETER repeat_penalty 1.1
PARAMETER stop <|im_end|>
PARAMETER stop <|endoftext|>
"@

Set-Content -Path $ModelfilePath -Value $modelfile -Encoding UTF8
Write-Host "Wrote Modelfile: $ModelfilePath"

Write-Host "Removing old Ollama model if it exists..."
ollama rm $ModelName 2>$null

Write-Host "Creating Ollama model..."
ollama create $ModelName -f $ModelfilePath

Write-Host ""
Write-Host "Verifying model appears in Ollama..."
ollama list

Write-Host ""
Write-Host "Quick run test. If this works, you can run your normal Ollama test script."
ollama run $ModelName "Return exactly: VERDICT: Needs Review"

Write-Host ""
Write-Host "Done. Next run:"
Write-Host ".\scripts\run_ollama_test_realistic_8gb_10000.ps1"
