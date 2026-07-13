import os
import torch
import json

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

print('Checking GPU...')
print(f'  GPU available : {torch.cuda.is_available()}')
print(f'  GPU name      : {torch.cuda.get_device_name(0)}')
print(f'  VRAM total    : {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB')

if not torch.cuda.is_available():
    raise RuntimeError('GPU not detected.')

# ── Load data ─────────────────────────────────────────────────────────────────
print('\nLoading training data...')
with open(r'C:\path\to\KYCTraining\data\kyc_training_data.json', 'r', encoding='utf-8') as f:
    raw_data = json.load(f)
print(f'  Loaded {len(raw_data):,} training pairs')

def format_record(item):
    return {'text': f"### Instruction:\n{item['prompt']}\n\n### Response:\n{item['response']}"}

dataset = Dataset.from_list([format_record(r) for r in raw_data])

# ── Tokenizer ─────────────────────────────────────────────────────────────────
print('\nLoading tokenizer...')
MODEL_NAME = 'Qwen/Qwen2.5-3B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'
print('  Tokenizer loaded')

# ── Tokenize — NO padding here, collator handles it ──────────────────────────
print('\nTokenizing dataset...')

def tokenize(example):
    result = tokenizer(
        example['text'],
        truncation=True,
        max_length=512,
        padding=False,          # no padding — dynamic padding in collator
    )
    result['labels'] = result['input_ids'].copy()
    return result

tokenized = dataset.map(
    tokenize,
    remove_columns=['text'],
    batched=False,
)
print(f'  Tokenized: {len(tokenized):,} records')

# ── Model ─────────────────────────────────────────────────────────────────────
print('\nLoading Qwen 2.5 3B...')
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map='cuda:0',
    torch_dtype=torch.bfloat16,
)
model.config.use_cache = False
print('  Model loaded')

# ── LoRA ──────────────────────────────────────────────────────────────────────
print('\nAdding LoRA adapters...')
lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    lora_dropout=0.05,
    bias='none',
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

torch.cuda.empty_cache()
free_vram = torch.cuda.mem_get_info()[0] / 1024**3
print(f'  Free VRAM before training: {free_vram:.1f} GB')

# ── Data collator — pads dynamically to longest sequence in each batch ────────
data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    model=model,
    padding=True,               # dynamic padding per batch
    pad_to_multiple_of=8,
    label_pad_token_id=-100,    # ignore padding in loss
)

# ── Training ──────────────────────────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=r'C:\path\to\KYCTraining\checkpoints',
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    warmup_steps=10,
    learning_rate=2e-4,
    bf16=True,
    fp16=False,
    logging_steps=25,
    save_steps=500,
    save_total_limit=2,
    report_to='none',
    dataloader_num_workers=0,
    dataloader_pin_memory=False,
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized,
    data_collator=data_collator,
)

print('\nStarting fine-tuning...')
print('  Model         : Qwen 2.5 3B')
print('  Expected time : 1.5 to 3 hours')
print('  Watch GPU in nvidia-smi — should be 80-100%')
print('  Loss prints every 25 steps')
print('  Do not close VS Code during training\n')

trainer.train()
print('\nTraining complete!')

# ── Save ──────────────────────────────────────────────────────────────────────
print('\nSaving model...')
SAVE_PATH = r'C:\path\to\KYCTraining\models\kyc_qwen25_finetuned_hf'
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print(f'\nModel saved to: {SAVE_PATH}')
print('\nNext step: convert to GGUF and load into Ollama')