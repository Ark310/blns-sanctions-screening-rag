"""Merge the trained LoRA adapter into the base Qwen model as a standard HF model.

This is the step before GGUF conversion for Ollama. It runs on CPU to avoid 8 GB VRAM
pressure. For Qwen2.5-3B, 32 GB system RAM is normally enough.
"""

from pathlib import Path
import os

# Force CPU merge to protect the 8 GB GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_NAME = os.environ.get("KYC_RUN_NAME", "kyc_qwen25_3b_lora")
ADAPTER_DIR = PROJECT_ROOT / "models" / f"{RUN_NAME}_adapter"
MERGED_DIR = PROJECT_ROOT / "models" / f"{RUN_NAME}_merged_hf"

if not ADAPTER_DIR.exists():
    raise FileNotFoundError(f"Adapter not found: {ADAPTER_DIR}. Run finetune_kyc.py first.")

print(f"Loading adapter from: {ADAPTER_DIR}")
model = AutoPeftModelForCausalLM.from_pretrained(
    str(ADAPTER_DIR),
    torch_dtype=torch.float16,
    device_map="cpu",
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)

tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR), trust_remote_code=True)

print("Merging LoRA into base model. This can take several minutes...")
merged = model.merge_and_unload()
MERGED_DIR.mkdir(parents=True, exist_ok=True)

print(f"Saving merged HF model to: {MERGED_DIR}")
merged.save_pretrained(str(MERGED_DIR), safe_serialization=True, max_shard_size="2GB")
tokenizer.save_pretrained(str(MERGED_DIR))
print("Done.")
print("Next optional step for Ollama: convert this merged HF folder to GGUF using llama.cpp.")
