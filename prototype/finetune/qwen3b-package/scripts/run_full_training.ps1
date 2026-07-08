# Full 3-epoch training run using the default Qwen2.5-3B model.
Remove-Item Env:\KYC_MAX_STEPS -ErrorAction SilentlyContinue
$env:KYC_RUN_NAME="kyc_qwen25_3b_lora"
python scripts\finetune_kyc.py
Remove-Item Env:\KYC_RUN_NAME -ErrorAction SilentlyContinue
