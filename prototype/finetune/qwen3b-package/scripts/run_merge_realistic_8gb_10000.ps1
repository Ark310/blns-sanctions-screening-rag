# Merge the realistic 8 GB 10,000-step LoRA adapter into the base Qwen model.
# This creates models\kyc_qwen25_3b_realistic_8gb_10000_merged_hf.

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

$env:KYC_RUN_NAME = "kyc_qwen25_3b_realistic_8gb_10000"
try {
    python scripts\merge_lora.py
    if ($LASTEXITCODE -ne 0) { throw "Merge failed with exit code $LASTEXITCODE" }
}
finally {
    Remove-Item Env:\KYC_RUN_NAME -ErrorAction SilentlyContinue
}
