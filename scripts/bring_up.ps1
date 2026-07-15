# Installs/verifies Ollama and pulls the required local models.
# Offline-first: only Ollama's model registry is contacted, over the local
# machine's internet connection, during this one-time setup.
Write-Host "== BLNS model bring-up =="

$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    Write-Host "Ollama not found. Install it with:"
    Write-Host "  winget install Ollama.Ollama"
    Write-Host "Then re-run this script."
    exit 1
}

Write-Host "Ollama found: $((ollama --version))"
Write-Host "Pulling LLM model qwen3:8b (this downloads several GB the first time)..."
ollama pull qwen3:8b
Write-Host "Pulling embedding model bge-m3..."
ollama pull bge-m3
Write-Host "Verifying models are available:"
ollama list
Write-Host "Done. Ollama serves at http://127.0.0.1:11434"
