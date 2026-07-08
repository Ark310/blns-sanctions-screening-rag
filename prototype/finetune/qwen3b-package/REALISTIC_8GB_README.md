# KYC Qwen2.5 3B - Realistic 8 GB 10,000-Step Patch

This patch keeps Qwen/Qwen2.5-3B-Instruct but uses a lighter 8 GB-friendly run:

- max_steps: 10000
- max_length: 512
- batch size: 1
- gradient accumulation: 4
- learning rate: 1e-4
- checkpoints every 500 steps
- run name: kyc_qwen25_3b_realistic_8gb_10000
- Ollama model name: kyc-qwen25-3b-realistic

Main commands:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
Get-ChildItem -Recurse | Unblock-File
python scripts\validate_data.py
.\scripts\run_train_realistic_8gb_10000.ps1
```

If training is interrupted:

```powershell
.\scripts\run_train_realistic_8gb_10000_resume.ps1
```

After training completes:

```powershell
.\scripts\run_test_realistic_8gb_10000.ps1
.\scripts\run_merge_realistic_8gb_10000.ps1
.\scripts\create_ollama_realistic_8gb_10000.ps1
.\scripts\run_ollama_test_realistic_8gb_10000.ps1
```

Do not use VS Code Run/Debug for training.
