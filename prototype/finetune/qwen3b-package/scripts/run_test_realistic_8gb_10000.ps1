# Test the realistic 8 GB 10,000-step LoRA adapter in Python before Ollama conversion.

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

$env:KYC_RUN_NAME = "kyc_qwen25_3b_realistic_8gb_10000"
try {
    python scripts\test_finetuned_model.py
    if ($LASTEXITCODE -ne 0) { throw "Adapter test failed with exit code $LASTEXITCODE" }
}
finally {
    Remove-Item Env:\KYC_RUN_NAME -ErrorAction SilentlyContinue
}
