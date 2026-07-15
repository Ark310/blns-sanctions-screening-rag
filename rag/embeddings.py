# package marker
import httpx


class Embedder:
    """Local embeddings via Ollama /api/embed."""

    def __init__(self, base_url, model, transport=None, timeout=120.0, batch_size: int = 64):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._transport = transport
        self.timeout = timeout
        self.batch_size = batch_size

    def _post(self, path, payload):
        if self._transport is not None:
            return self._transport(payload)
        resp = httpx.post(f"{self.base_url}{path}", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return []
        embeddings = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start:start + self.batch_size]
            data = self._post("/api/embed", {"model": self.model, "input": chunk})
            embeddings.extend(data["embeddings"])
        return embeddings
