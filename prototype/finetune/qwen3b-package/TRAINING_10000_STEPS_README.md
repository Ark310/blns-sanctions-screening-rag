# KYC Qwen2.5 3B - 10,000 Step Training Patch

Copy this patch into your existing KYCTraining_Qwen3B folder.

Main commands:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
Get-ChildItem -Recurse | Unblock-File
python scripts\validate_data.py
.\scripts\run_train_10000.ps1
```

If training is interrupted:

```powershell
.\scripts\run_train_10000_resume.ps1
```

After training completes:

```powershell
.\scripts\run_test_10000.ps1
.\scripts\run_merge_10000.ps1
.\scripts\create_ollama_10000.ps1
.\scripts\run_ollama_test_10000.ps1
```

Do not use VS Code Run/Debug for training.
