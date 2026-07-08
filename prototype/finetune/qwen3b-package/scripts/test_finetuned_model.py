"""Quick inference test for the trained LoRA adapter before GGUF/Ollama conversion."""

import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = os.environ.get("KYC_BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
RUN_NAME = os.environ.get("KYC_RUN_NAME", "kyc_qwen25_3b_lora")
ADAPTER_DIR = PROJECT_ROOT / "models" / f"{RUN_NAME}_adapter"

SYSTEM_PROMPT = (
    "You are a KYC compliance assistant for a financial institution. "
    "Always respond using VERDICT, CONFIDENCE, REASON, and SUMMARY."
)
TEST_PROMPT = """Evaluate this sanction list match and provide a structured verdict.

SCREENED FIELDS: FULL_NAME
INPUT VALUE: Karim Al-Nadeem

SANCTION LIST MATCH:
  Entity name: Kareem Al Nadim
  Full name on list: Kareem Al Nadim
  Match score: 0.87
  Source list: OFAC

Provide:
VERDICT: [True Hit / False Positive / Needs Review]
CONFIDENCE: [High / Medium / Low]
REASON: [2-3 sentence explanation]
SUMMARY: [Professional paragraph for the compliance officer]"""

if not ADAPTER_DIR.exists():
    raise FileNotFoundError(f"Adapter not found: {ADAPTER_DIR}. Run finetune_kyc.py first.")

if not torch.cuda.is_available():
    raise RuntimeError("GPU not detected.")

bf16_ok = torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if bf16_ok else torch.float16

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype,
)

tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR), trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map={"": 0},
    torch_dtype=compute_dtype,
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base, str(ADAPTER_DIR))
model.eval()

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": TEST_PROMPT},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

with torch.no_grad():
    output = model.generate(
        **inputs,
        max_new_tokens=300,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.eos_token_id,
    )

print(tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip())
