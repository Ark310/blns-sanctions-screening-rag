# Repairs the main Python package stack after the older create_ollama script installed
# llama.cpp converter requirements into global Python and replaced GPU torch with CPU torch.
# Run this only if you want the main Python training/test stack restored.

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

Write-Host "Working folder: $ProjectRoot"
Write-Host "Repairing main Python Qwen GPU training stack..."

python -m pip uninstall unsloth unsloth_zoo xformers trl -y
python -m pip uninstall torch torchvision torchaudio -y

python -m pip install --upgrade pip wheel setuptools
python -m pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

python -m pip install --upgrade `
    transformers==5.13.0 `
    datasets==5.0.0 `
    accelerate `
    peft `
    bitsandbytes `
    safetensors `
    sentencepiece `
    protobuf==7.35.1 `
    numpy==2.4.6 `
    pandas `
    scipy `
    scikit-learn `
    pyodbc `
    huggingface-hub==1.22.0

python -m pip check

python -c "import torch, transformers, accelerate, peft, bitsandbytes, datasets, numpy, google.protobuf; print('torch:', torch.__version__); print('cuda:', torch.version.cuda); print('GPU:', torch.cuda.is_available()); print('Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU'); print('transformers:', transformers.__version__); print('datasets:', datasets.__version__); print('numpy:', numpy.__version__); print('protobuf:', google.protobuf.__version__)"

Write-Host "Repair complete."
