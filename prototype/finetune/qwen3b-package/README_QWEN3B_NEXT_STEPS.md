# KYC Qwen2.5-3B Fine-Tuning - Clean Next Steps

This package replaces the old Mistral/Llama 7B/8B training path with Qwen/Qwen2.5-3B-Instruct.
It uses standard Transformers + PEFT + bitsandbytes QLoRA, not Unsloth.

## What changed

- Removed Mistral 7B from `scripts/finetune_kyc.py`.
- Default model is now `Qwen/Qwen2.5-3B-Instruct`.
- The training script uses relative paths, so it works from `C:\KYCTraining` or `C:\path\to\KYCTraining`.
- The script saves a LoRA adapter to `models\kyc_qwen25_3b_lora_adapter`.
- Added a 50-step smoke test script before the full run.
- Added a merge script for later Ollama/GGUF conversion.

## Clean run order

Open PowerShell as Administrator.

```powershell
cd C:\path\to\KYCTraining
```

If your folder is actually `C:\KYCTraining`, use:

```powershell
cd C:\KYCTraining
```

### 1. Install the corrected stack

```powershell
.\scripts\install_qwen_stack_main_python.ps1
```

Stop if `pip check` reports conflicts or if `GPU available` is False.

### 2. Validate the existing training data

```powershell
python scripts\validate_data.py
```

You only need to rerun export if the data file is missing or you want fresh SQL data.

### 3. Smoke test training first

```powershell
.\scripts\run_smoke_test.ps1
```

This runs only 50 steps. Stop here if it crashes or if speed is still extreme.

### 4. Full training run

```powershell
.\scripts\run_full_training.ps1
```

Open a second PowerShell to monitor GPU:

```powershell
nvidia-smi -l 5
```

### 5. Test the trained adapter

```powershell
python scripts\test_finetuned_model.py
```

### 6. Merge the LoRA adapter for later GGUF/Ollama conversion

```powershell
python scripts\merge_lora.py
```

The merged Hugging Face model will be saved under:

```text
models\kyc_qwen25_3b_lora_merged_hf
```

## Important notes

- Do not run training with the VS Code Debug button.
- Do not use the old Unsloth/Mistral script for this machine.
- The full run still uses your full 134,952-record training data unless you set `KYC_MAX_STEPS`.
- The smoke test creates a separate adapter named `kyc_qwen25_3b_smoke_adapter`.
- The full run creates `kyc_qwen25_3b_lora_adapter`.
