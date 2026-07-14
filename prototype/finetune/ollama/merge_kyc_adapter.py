import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = r"Qwen/Qwen2.5-3B-Instruct"

ADAPTER_PATH = r"C:\path\to\KYCTraining\models\kyc_qwen25_finetuned_hf"

OUTPUT_PATH = r"C:\path\to\KYC_GGUF_Conversion\kyc_qwen25_merged_hf"

print("Checking adapter folder...")

required_files = [
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
]

for file_name in required_files:
    file_path = os.path.join(ADAPTER_PATH, file_name)
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Missing required file: {file_path}")

print("Adapter folder looks correct.")
print(f"Base model: {BASE_MODEL}")
print(f"Adapter path: {ADAPTER_PATH}")
print(f"Output path: {OUTPUT_PATH}")

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER_PATH,
    trust_remote_code=True
)

print("Loading base model on CPU...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="cpu",
    low_cpu_mem_usage=True,
    trust_remote_code=True
)

print("Loading trained adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    device_map="cpu"
)

print("Merging adapter into base model...")

merged_model = model.merge_and_unload()

print("Saving merged full Hugging Face model...")

os.makedirs(OUTPUT_PATH, exist_ok=True)

merged_model.save_pretrained(
    OUTPUT_PATH,
    safe_serialization=True,
    max_shard_size="4GB"
)

tokenizer.save_pretrained(OUTPUT_PATH)

print()
print("SUCCESS")
print("Merged full model saved here:")
print(OUTPUT_PATH)