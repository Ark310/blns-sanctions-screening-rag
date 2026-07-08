# Run this from an Administrator PowerShell at the KYCTraining folder.
# It removes the Unsloth pieces that caused the Mistral fused-loss path and installs a PEFT/Transformers QLoRA stack.

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "Working folder:" (Get-Location)

python -m pip install --upgrade pip wheel setuptools

# Remove packages that were part of the old Mistral/Unsloth path.
python -m pip uninstall unsloth unsloth_zoo xformers trl -y

# RTX 50-series Windows setups often need a recent CUDA 12.8 PyTorch build.
python -m pip install --upgrade --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# Core non-Unsloth QLoRA training stack.
python -m pip install --upgrade transformers accelerate peft bitsandbytes datasets safetensors sentencepiece protobuf pyodbc pandas scipy scikit-learn

python -m pip check
python scripts\print_env.py
