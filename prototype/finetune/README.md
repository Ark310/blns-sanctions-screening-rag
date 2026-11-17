# Prototype: fine-tuning a local model on analyst verdicts (6–14 Jul 2026)

> **Superseded.** This was the first approach. It was replaced by the grounded RAG engine at the
> repo root on 14 Jul 2026. It's kept to show the journey; see [docs/JOURNEY.md](../../docs/JOURNEY.md) §1.

## What it did

1. `scripts/export_training_data.py` reads labelled historical screening alerts from SQL Server
   (true hit, false positive, needs review, plus the analyst remark). It writes instruction
   pairs: the prompt holds the screened fields, list match, score and listing reason; the answer
   holds verdict, confidence, reason and summary. The connection is a placeholder
   (`YOUR_SQL_SERVER` / `YOUR_DATABASE`), and **no data is included**.
2. `scripts/finetune_kyc.py` LoRA-tunes a base model on those pairs. The first version targeted
   Mistral-7B-Instruct. The later versions target **Qwen2.5-3B-Instruct** in 4-bit QLoRA
   (Transformers + PEFT + bitsandbytes) so it fits on an 8 GB GPU.
3. `qwen3b-package/` is a self-contained variant with a 50-step smoke test, a full run,
   "10,000-step" and "realistic 8 GB" profiles, adapter testing, LoRA merge, and scripts to build,
   diagnose and recreate the Ollama model from a GGUF.
4. `ollama/` merges the adapter for GGUF conversion (llama.cpp's `convert_hf_to_gguf.py`, not
   included) and holds the Ollama Modelfiles. Each iteration added stricter grounding rules, and
   there's a clean base-model Modelfile for A/B.

## Outcome

- Full run: 134,952 pairs, 1 epoch, 33,738 steps, LoRA r=16, loss 1.80 → 0.13.
- On spot checks, the model reproduced the export's own fallback sentence as "reasoning",
  asserted audit steps that never happened, and in one case looped for thousands of lines. It
  couldn't cite precedents, and every new analyst decision would have meant retraining.
- **Lesson:** case-specific facts belong in retrieval. The RAG design that replaced this keeps
  the LLM as the reasoner but grounds it in retrieved, citable precedents and a deterministic
  comparison trace.

## Not included

Training data, checkpoints, adapters, merged weights, GGUF files, the Unsloth compile cache,
llama.cpp, and test cases and results (these contained real screening subjects).

Paths in the scripts were rewritten to `C:\path\to\…`. Adjust them to your layout.
