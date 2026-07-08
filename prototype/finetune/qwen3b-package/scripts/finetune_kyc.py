"""
KYC LoRA fine-tuning script - Windows + RTX 5060 Ti 8 GB friendly.

Default base model: Qwen/Qwen2.5-3B-Instruct
Why this script exists:
- Removes Mistral 7B from the training path.
- Avoids Unsloth fused cross entropy, which previously failed on low free VRAM.
- Uses relative project paths, so it works from C:/KYCTraining or Desktop/KYCTraining.
- Keeps LoRA/QLoRA training but uses a smaller model that has room to train on 8 GB VRAM.

Run from PowerShell at the project root:
    python scripts\finetune_kyc.py

Optional smoke test first:
    set KYC_MAX_STEPS=50
    set KYC_RUN_NAME=kyc_qwen25_3b_smoke
    python scripts\finetune_kyc.py
"""

import os
# Set allocator behavior before importing torch.
# expandable_segments is not supported on your Windows setup, so avoid it.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")

import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

# -----------------------------------------------------------------------------
# Project paths - no hard-coded C:\KYCTraining or Desktop path.
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "data" / "kyc_training_data.json"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
MODEL_ROOT = PROJECT_ROOT / "models"

# -----------------------------------------------------------------------------
# Training config - change only here if needed.
# -----------------------------------------------------------------------------
MODEL_NAME = os.environ.get("KYC_BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
RUN_NAME = os.environ.get("KYC_RUN_NAME", "kyc_qwen25_3b_lora")
OUTPUT_DIR = CHECKPOINT_DIR / RUN_NAME
ADAPTER_DIR = MODEL_ROOT / f"{RUN_NAME}_adapter"

MAX_LENGTH = int(os.environ.get("KYC_MAX_LENGTH", "1024"))
NUM_EPOCHS = float(os.environ.get("KYC_NUM_EPOCHS", "3"))
MAX_STEPS = int(os.environ.get("KYC_MAX_STEPS", "0"))  # 0 = full run

PER_DEVICE_BATCH = int(os.environ.get("KYC_BATCH_SIZE", "1"))
GRAD_ACCUM_STEPS = int(os.environ.get("KYC_GRAD_ACCUM", "8"))
LEARNING_RATE = float(os.environ.get("KYC_LR", "2e-4"))
SAVE_STEPS = int(os.environ.get("KYC_SAVE_STEPS", "500"))
LOGGING_STEPS = int(os.environ.get("KYC_LOGGING_STEPS", "25"))
SAVE_TOTAL_LIMIT = int(os.environ.get("KYC_SAVE_TOTAL_LIMIT", "6"))
RESUME_TRAINING = os.environ.get("KYC_RESUME", "0").strip().lower() in {"1", "true", "yes", "y"}

SYSTEM_PROMPT = (
    "You are a KYC compliance assistant for a financial institution. "
    "Evaluate sanction screening results and always respond using: "
    "VERDICT, CONFIDENCE, REASON, and SUMMARY."
)


def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def latest_checkpoint(output_dir: Path) -> Path | None:
    """Return the newest Hugging Face checkpoint folder, or None."""
    if not output_dir.exists():
        return None
    found: list[tuple[int, Path]] = []
    for child in output_dir.glob("checkpoint-*"):
        if not child.is_dir():
            continue
        try:
            step = int(child.name.split("checkpoint-", 1)[1])
        except Exception:
            continue
        found.append((step, child))
    if not found:
        return None
    return max(found, key=lambda x: x[0])[1]


def require_gpu() -> None:
    print_header("Checking GPU")
    print(f"GPU available : {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU not detected. Stop here and fix PyTorch/CUDA first.")
    print(f"GPU name      : {torch.cuda.get_device_name(0)}")
    print(f"VRAM total    : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"Torch version : {torch.__version__}")
    print(f"Torch CUDA    : {torch.version.cuda}")


def load_training_json() -> list[dict]:
    print_header("Loading training data")
    print(f"Data file: {DATA_FILE}")
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Training data not found: {DATA_FILE}\n"
            "Run scripts\\export_training_data.py first or copy kyc_training_data.json into the data folder."
        )
    with DATA_FILE.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    print(f"Loaded records: {len(raw):,}")
    if not raw:
        raise RuntimeError("Training data file is empty.")
    return raw


def build_chat_text(tokenizer, prompt: str, response: str) -> tuple[str, str]:
    """Return full chat text and prompt-only text for response-only loss masking."""
    messages_prompt = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    messages_full = messages_prompt + [{"role": "assistant", "content": response}]

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        full_text = tokenizer.apply_chat_template(
            messages_full,
            tokenize=False,
            add_generation_prompt=False,
        )
        prompt_text = tokenizer.apply_chat_template(
            messages_prompt,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        # Fallback format if a tokenizer has no chat template.
        prompt_text = (
            f"### System:\n{SYSTEM_PROMPT}\n\n"
            f"### User:\n{prompt}\n\n"
            f"### Assistant:\n"
        )
        full_text = prompt_text + response + (tokenizer.eos_token or "")
    return full_text, prompt_text


def tokenize_dataset(raw_data: list[dict], tokenizer) -> Dataset:
    print_header("Tokenizing dataset")

    dataset = Dataset.from_list(raw_data)

    def tokenize_one(example):
        full_text, prompt_text = build_chat_text(tokenizer, example["prompt"], example["response"])

        full = tokenizer(
            full_text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
            add_special_tokens=False,
        )
        prompt = tokenizer(
            prompt_text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
            add_special_tokens=False,
        )

        labels = list(full["input_ids"])
        prompt_len = min(len(prompt["input_ids"]), len(labels))
        labels[:prompt_len] = [-100] * prompt_len

        # If truncation removed the full assistant answer, keep the example but avoid a bad loss.
        if all(x == -100 for x in labels):
            labels[-1] = full["input_ids"][-1]

        full["labels"] = labels
        return full

    tokenized = dataset.map(
        tokenize_one,
        remove_columns=dataset.column_names,
        desc="Tokenizing KYC records",
    )
    print(f"Tokenized records: {len(tokenized):,}")
    return tokenized


def load_model_and_tokenizer():
    print_header(f"Loading base model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bf16_ok = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16_ok else torch.float16
    print(f"Using compute dtype: {'bf16' if bf16_ok else 'fp16'}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    print("Base model loaded.")
    return model, tokenizer, bf16_ok


def add_lora(model):
    print_header("Adding LoRA adapters")
    lora_config = LoraConfig(
        r=8,
        lora_alpha=8,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


def main() -> None:
    require_gpu()
    raw_data = load_training_json()
    model, tokenizer, bf16_ok = load_model_and_tokenizer()
    tokenized = tokenize_dataset(raw_data, tokenizer)
    model = add_lora(model)

    torch.cuda.empty_cache()
    free_gb = torch.cuda.mem_get_info()[0] / 1024**3
    print(f"\nFree VRAM before training: {free_gb:.2f} GB")

    print_header("Training setup")
    print(f"Project root              : {PROJECT_ROOT}")
    print(f"Run name                  : {RUN_NAME}")
    print(f"Output checkpoints        : {OUTPUT_DIR}")
    print(f"Adapter save path         : {ADAPTER_DIR}")
    print(f"Max sequence length       : {MAX_LENGTH}")
    print(f"Epochs                    : {NUM_EPOCHS}")
    print(f"Batch size per device     : {PER_DEVICE_BATCH}")
    print(f"Gradient accumulation     : {GRAD_ACCUM_STEPS}")
    print(f"Effective batch size      : {PER_DEVICE_BATCH * GRAD_ACCUM_STEPS}")
    if MAX_STEPS > 0:
        print(f"Limited training max_steps: {MAX_STEPS}")
    print(f"Save every N steps        : {SAVE_STEPS}")
    print(f"Keep checkpoints          : {SAVE_TOTAL_LIMIT}")
    print(f"Resume requested          : {RESUME_TRAINING}")

    training_kwargs = dict(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        warmup_steps=10,
        learning_rate=LEARNING_RATE,
        bf16=bf16_ok,
        fp16=not bf16_ok,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
    )
    if MAX_STEPS > 0:
        training_kwargs["max_steps"] = MAX_STEPS

    args = TrainingArguments(**training_kwargs)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    print_header("Starting fine-tuning")
    print("Do not launch this through VS Code Debug. Use PowerShell only.")
    print("Open a second PowerShell and run: nvidia-smi -l 5")

    resume_from = None
    if RESUME_TRAINING:
        resume_from = latest_checkpoint(OUTPUT_DIR)
        if resume_from is None:
            print("Resume requested, but no checkpoint was found. Starting from step 0.")
        else:
            print(f"Resuming from checkpoint: {resume_from}")

    trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)

    print_header("Saving LoRA adapter")
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    print(f"Saved adapter to: {ADAPTER_DIR}")
    print("Next: run scripts\\test_finetuned_model.py, then merge/convert if you need Ollama.")


if __name__ == "__main__":
    main()
