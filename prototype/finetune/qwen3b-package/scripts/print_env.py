import sys
import importlib.metadata as md

print("Python:", sys.version)
for pkg in ["torch", "transformers", "accelerate", "peft", "bitsandbytes", "datasets", "safetensors"]:
    try:
        print(f"{pkg}:", md.version(pkg))
    except md.PackageNotFoundError:
        print(f"{pkg}: NOT INSTALLED")

try:
    import torch
    print("GPU available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU name:", torch.cuda.get_device_name(0))
        print("Torch CUDA:", torch.version.cuda)
        print("VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
except Exception as e:
    print("Torch check failed:", repr(e))
