# KYC Qwen2.5 3B - realistic 8 GB GPU 10,000-step run.
# This is optimized for RTX 5060 Ti 8 GB on Windows.
# Run from PowerShell at the KYCTraining_Qwen3B project root. Do not use VS Code Debug.

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

Write-Host "Working folder: $ProjectRoot"
Write-Host "Starting REALISTIC 8 GB optimized 10,000-step Qwen training run..."
Write-Host "Settings: max_length=512, grad_accum=4, batch=1, lr=1e-4, max_steps=10000"

$env:KYC_MAX_STEPS = "10000"
$env:KYC_RUN_NAME = "kyc_qwen25_3b_realistic_8gb_10000"
$env:KYC_MAX_LENGTH = "512"
$env:KYC_BATCH_SIZE = "1"
$env:KYC_GRAD_ACCUM = "4"
$env:KYC_LR = "1e-4"
$env:KYC_SAVE_STEPS = "500"
$env:KYC_SAVE_TOTAL_LIMIT = "6"
$env:KYC_LOGGING_STEPS = "25"
$env:KYC_NUM_EPOCHS = "1"
Remove-Item Env:\KYC_RESUME -ErrorAction SilentlyContinue

try {
    python scripts\finetune_kyc.py
    if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
}
finally {
    Remove-Item Env:\KYC_MAX_STEPS -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_RUN_NAME -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_MAX_LENGTH -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_BATCH_SIZE -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_GRAD_ACCUM -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_LR -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_SAVE_STEPS -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_SAVE_TOTAL_LIMIT -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_LOGGING_STEPS -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_NUM_EPOCHS -ErrorAction SilentlyContinue
    Remove-Item Env:\KYC_RESUME -ErrorAction SilentlyContinue
}
