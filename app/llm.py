import json

import httpx
from pydantic import BaseModel, ValidationError


class LLMError(RuntimeError):
    pass


class LLMClient:
    """Thin client over Ollama's /api/chat with JSON-validated helpers."""

    def __init__(self, base_url, model, temperature=0.0, max_retries=2,
                 transport=None, timeout=120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self._transport = transport  # callable(payload) -> dict (for tests)
        self.timeout = timeout

    def _post(self, path, payload, timeout=None):
        if self._transport is not None:
            return self._transport(payload)
        resp = httpx.post(f"{self.base_url}{path}", json=payload, timeout=timeout or self.timeout)
        resp.raise_for_status()
        return resp.json()

    def chat_text(self, system, user, fmt=None, think=None, num_ctx=None):
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": self.temperature},
        }
        if fmt is not None:
            payload["format"] = fmt
        if think is not None:          # None = Ollama's default (unchanged for /fast, /fastv2)
            payload["think"] = think
        if num_ctx is not None:        # context window override (fastv4.5); None = model default
            payload["options"]["num_ctx"] = num_ctx
        data = self._post("/api/chat", payload)
        return data["message"]["content"]

    def chat_json_traced(self, system, user, schema: type[BaseModel], model=None, think=None, num_ctx=None,
                         timeout=None):
        """chat_json for the model tests: optionally another model, and also returns
        what the call cost - (result, info). info: model, load_s, prompt_tokens,
        prompt_s, output_tokens, output_s, total_s, thinking, attempts. `think` may be
        True/False or a level ("low" / "medium" / "high") for models that take one;
        `timeout` (seconds) overrides the client's for this call."""
        payload = {
            "model": model or self.model, "stream": False, "format": "json",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": self.temperature},
        }
        if think is not None:
            payload["think"] = think
        if num_ctx is not None:
            payload["options"]["num_ctx"] = num_ctx
        info = dict(model=payload["model"], load_s=0.0, prompt_tokens=0, prompt_s=0.0, output_tokens=0,
                    output_s=0.0, total_s=0.0, thinking="", attempts=0)
        last_err = None
        for _ in range(self.max_retries + 1):
            info["attempts"] += 1
            data = self._post("/api/chat", payload, timeout=timeout)
            for key, src, scale in (("load_s", "load_duration", 1e9), ("prompt_tokens", "prompt_eval_count", 1),
                                    ("prompt_s", "prompt_eval_duration", 1e9), ("output_tokens", "eval_count", 1),
                                    ("output_s", "eval_duration", 1e9), ("total_s", "total_duration", 1e9)):
                info[key] += (data.get(src) or 0) / scale
            info["thinking"] = data["message"].get("thinking") or ""
            try:
                return schema.model_validate(json.loads(data["message"]["content"])), info
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                payload["messages"][1]["content"] = (user + "\n\nYour previous reply was invalid. Respond with "
                                                     "ONLY a valid JSON object matching the required schema.")
        raise LLMError(f"No valid JSON after {self.max_retries + 1} attempts: {last_err}")

    def chat_json(self, system, user, schema: type[BaseModel], think=None, num_ctx=None):
        last_err = None
        user_aug = user
        for _ in range(self.max_retries + 1):
            content = self.chat_text(system, user_aug, fmt="json", think=think, num_ctx=num_ctx)
            try:
                return schema.model_validate(json.loads(content))
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                user_aug = (
                    user
                    + "\n\nYour previous reply was invalid. Respond with ONLY a "
                    "valid JSON object matching the required schema."
                )
        raise LLMError(f"No valid JSON after {self.max_retries + 1} attempts: {last_err}")
