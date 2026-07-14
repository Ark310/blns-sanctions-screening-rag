# package marker
import httpx


class Embedder:
    """Local embeddings via Ollama /api/embed."""

    def __init__(self, base_url, model, transport=None, timeout=120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._transport = transport
        self.timeout = timeout

    def _post(self, path, payload):
        if self._transport is not None:
            return self._transport(payload)
        resp = httpx.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        data = self._post("/api/embed", {"model": self.model, "input": texts})
        return data["embeddings"]
