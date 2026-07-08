# Runs only 50 optimizer steps to prove the model trains before the full run.
$env:KYC_MAX_STEPS="50"
$env:KYC_RUN_NAME="kyc_qwen25_3b_smoke"
python scripts\finetune_kyc.py
Remove-Item Env:\KYC_MAX_STEPS -ErrorAction SilentlyContinue
Remove-Item Env:\KYC_RUN_NAME -ErrorAction SilentlyContinue
