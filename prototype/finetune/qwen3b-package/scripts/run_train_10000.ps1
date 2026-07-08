# KYC Qwen2.5 3B - 10,000 step training run.
# Run this from the KYCTraining_Qwen3B project root in PowerShell, not VS Code.

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

Write-Host "Working folder: $ProjectRoot"
Write-Host "Starting 10,000-step Qwen training run..."

$env:KYC_MAX_STEPS = "10000"
$env:KYC_RUN_NAME = "kyc_qwen25_3b_train_10000"
$env:KYC_SAVE_STEPS = "500"
$env:KYC_SAVE_TOTAL_LIMIT = "6"
$env:KYC_LOGGING_STEPS = "25"
$env:KYC_NUM_EPOCHS = "3"
Remove-Item Env:\KYC_RESUME -ErrorAction SilentlyContinue

try {
    python scripts\finetune_kyc.py
    if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
}
finally {
    Remove-Item Env:\KYC_MAX_STEPS -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_RUN_NAME -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_SAVE_STEPS -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_SAVE_TOTAL_LIMIT -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_LOGGING_STEPS -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_NUM_EPOCHS -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_RESUME -ErrorAction SilentlyContinue
}
