"""Model tests: /adjudicate/modeltest/<model>.

fastv4.4 exactly (exact repeat -> CLEAR, score < 0.80 -> CLEAR, up to 10 similar past
whitelisted cases, one AI call, CLEAR must cite a shown case whose analyst reason still
holds), with the AI call made by the model under test, thinking ON and a 12,288-token
window. The response adds `model_test`: the model, the AI's OWN decision before
Python's checks, whether Python overrode it, the time the call took (load time kept
apart) and the model's thinking.
"""
from app.pipeline_fastv4_4 import adjudicate_fastv4_4
from app.prompts_model_test import MODIFIED_SYSTEM
from models.adjudication import ModelTestAdjudicationResult

NUM_CTX = 12288
# Thinking models can take minutes on one alert; the engine's normal 120 s limit would cut
# them off. The model tests wait up to 15 minutes per AI call.
TIMEOUT_S = 900

# key -> the Ollama model, its thinking setting and the label shown in reports. An entry with
# `system` replaces fastv4.4's instructions with that text (the alert and cases are unchanged).
MODEL_TESTS = {
    "qwen3-4b-thinking": dict(model="qwen3:4b-thinking-2507-q4_K_M", think=True,
                              label="Qwen3 4B Thinking (2507)"),
    "deepseek-r1-8b": dict(model="deepseek-r1:8b", think=True, label="DeepSeek-R1 8B"),
    "gpt-oss-20b": dict(model="gpt-oss:20b", think="medium", label="gpt-oss 20B (medium thinking)"),
    "gpt-oss-20b-high": dict(model="gpt-oss:20b", think="high", label="gpt-oss 20B (high thinking)"),
    "qwen3-30b-a3b-thinking": dict(model="qwen3:30b-a3b-thinking-2507-q4_K_M", think=True,
                                   label="Qwen3 30B-A3B Thinking (2507)"),
    "modified-prompt-gpt-oss-20b": dict(model="gpt-oss:20b", think="medium", system=MODIFIED_SYSTEM,
                                        label="Modified prompt - gpt-oss 20B (medium thinking)"),
    "qwen3-8b": dict(model="qwen3:8b", think=True, label="Qwen3 8B (current model, thinking on)"),
    "modified-prompt-qwen3-8b": dict(model="qwen3:8b", think=True, system=MODIFIED_SYSTEM,
                                     label="Modified prompt - Qwen3 8B (current model, thinking on)"),
}


class _ModelUnderTest:
    """Stands in for the engine's LLM inside fastv4.4: same chat_json, but the call goes
    to the model under test and what it cost is recorded."""

    def __init__(self, llm, model, think, system=None):
        self.llm, self.model, self.think, self.system = llm, model, think, system
        self.info, self.judgement, self.error = None, None, None

    def chat_json(self, system, user, schema, think=None, num_ctx=None):
        try:
            self.judgement, self.info = self.llm.chat_json_traced(self.system or system, user, schema,
                                                                  model=self.model,
                                                                  think=self.think, num_ctx=NUM_CTX,
                                                                  timeout=TIMEOUT_S)
        except Exception as e:                                    # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"[:300]
            raise
        return self.judgement


def adjudicate_model_test(key, case, *, llm, store, history, settings) -> ModelTestAdjudicationResult:
    spec = MODEL_TESTS[key]
    under_test = _ModelUnderTest(llm, spec["model"], spec["think"], spec.get("system"))
    r = adjudicate_fastv4_4(case, llm=under_test, store=store, history=history, settings=settings)
    j, info = under_test.judgement, under_test.info or {}
    out_s = info.get("output_s") or 0.0
    # With thinking on, Ollama's eval_count / eval_duration cover only the final answer,
    # not the thinking, so the writing time is what is left after loading and reading.
    writing_s = (info.get("total_s") or 0.0) - (info.get("load_s") or 0.0) - (info.get("prompt_s") or 0.0)
    test = dict(
        key=key, label=spec["label"], model=spec["model"], think=spec["think"], num_ctx=NUM_CTX,
        prompt="modified" if spec.get("system") else "fastv4.4",
        ai_called=under_test.judgement is not None or under_test.error is not None,
        ai_decision=j.decision if j else None, ai_confidence=j.confidence if j else None,
        ai_cited=list(j.cited_cases) if j else [], ai_reasoning=j.reasoning if j else None,
        python_overrode=bool(j) and r.disposition != j.decision, error=under_test.error,
        seconds_without_load=round((info.get("total_s") or 0.0) - (info.get("load_s") or 0.0), 2),
        load_s=round(info.get("load_s") or 0.0, 2), prompt_tokens=info.get("prompt_tokens", 0),
        prompt_s=round(info.get("prompt_s") or 0.0, 2), output_tokens=info.get("output_tokens", 0),
        output_s=round(out_s, 2), writing_s=round(max(0.0, writing_s), 2),
        attempts=info.get("attempts", 0), thinking=info.get("thinking", ""),
        thinking_words=len((info.get("thinking") or "").split()))
    return ModelTestAdjudicationResult(**r.model_dump(), model_test=test)
