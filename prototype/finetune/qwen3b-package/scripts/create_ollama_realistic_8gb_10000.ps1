# Create an Ollama model from the realistic 8 GB 10,000-step Qwen model.
# This downloads llama.cpp conversion scripts if needed, converts the merged HF model to GGUF,
# then registers the model in Ollama as kyc-qwen25-3b-realistic.

$ErrorActionPreference = "Stop"
$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $ProjectRoot

$RunName = "kyc_qwen25_3b_realistic_8gb_10000"
$OllamaModelName = "kyc-qwen25-3b-realistic"
$MergedDir = Join-Path $ProjectRoot "models\${RunName}_merged_hf"
$GgufPath = Join-Path $ProjectRoot "models\${RunName}_f16.gguf"
$ModelfilePath = Join-Path $ProjectRoot "Modelfile.${RunName}.ollama"
$ToolsDir = Join-Path $ProjectRoot "tools"
$LlamaDir = Join-Path $ToolsDir "llama.cpp"
$ConvertScript = Join-Path $LlamaDir "convert_hf_to_gguf.py"

Write-Host "Working folder: $ProjectRoot"
Write-Host "Ollama model name: $OllamaModelName"

if (!(Test-Path $MergedDir)) {
    Write-Host "Merged model not found. Running merge first..."
    $env:KYC_RUN_NAME = $RunName
    try {
        python scripts\merge_lora.py
        if ($LASTEXITCODE -ne 0) { throw "Merge failed with exit code $LASTEXITCODE" }
    }
    finally {
        Remove-Item Env:\KYC_RUN_NAME -ErrorAction SilentlyContinue
    }
}

if (!(Test-Path $ConvertScript)) {
    Write-Host "llama.cpp converter not found. Downloading llama.cpp zip..."
    New-Item -ItemType Directory -Path $ToolsDir -Force | Out-Null
    $ZipPath = Join-Path $ToolsDir "llama.cpp-master.zip"
    $Extracted = Join-Path $ToolsDir "llama.cpp-master"
    Invoke-WebRequest -Uri "https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.zip" -OutFile $ZipPath
    Expand-Archive $ZipPath $ToolsDir -Force
    if (Test-Path $LlamaDir) { Remove-Item $LlamaDir -Recurse -Force }
    Rename-Item $Extracted "llama.cpp"
}

if (!(Test-Path $ConvertScript)) {
    throw "Could not find llama.cpp convert_hf_to_gguf.py after download."
}

$ReqCandidates = @(
    (Join-Path $LlamaDir "requirements\requirements-convert_hf_to_gguf.txt"),
    (Join-Path $LlamaDir "requirements.txt")
)
foreach ($Req in $ReqCandidates) {
    if (Test-Path $Req) {
        Write-Host "Installing llama.cpp converter requirements: $Req"
        python -m pip install -r $Req
        if ($LASTEXITCODE -ne 0) { throw "pip install failed for $Req" }
        break
    }
}

if (!(Test-Path $GgufPath)) {
    Write-Host "Converting merged Hugging Face model to F16 GGUF..."
    python $ConvertScript $MergedDir --outfile $GgufPath --outtype f16
    if ($LASTEXITCODE -ne 0) { throw "GGUF conversion failed with exit code $LASTEXITCODE" }
}
else {
    Write-Host "GGUF already exists: $GgufPath"
}

$Modelfile = @"
FROM ./models/${RunName}_f16.gguf

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.1
PARAMETER num_ctx 2048
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"

TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}"""

SYSTEM """
You are a KYC compliance assistant for a financial institution.
You evaluate sanction list matches from the SCREENING_RESULTS screening system.
Always respond in exactly this format:
VERDICT: [True Hit / False Positive / Needs Review]
CONFIDENCE: [High / Medium / Low]
REASON: [2-3 sentence explanation]
SUMMARY: [One professional paragraph suitable for a compliance report]
"""
"@

Set-Content -Path $ModelfilePath -Value $Modelfile -Encoding UTF8
Write-Host "Wrote Modelfile: $ModelfilePath"

Write-Host "Checking Ollama..."
ollama --version
if ($LASTEXITCODE -ne 0) { throw "Ollama was not found. Install or start Ollama first." }

Write-Host "Creating quantized Ollama model. This can take a while..."
ollama create --quantize q4_K_M $OllamaModelName -f $ModelfilePath
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Quantized create failed. Trying without --quantize as a fallback."
    ollama create $OllamaModelName -f $ModelfilePath
    if ($LASTEXITCODE -ne 0) { throw "ollama create failed." }
}

Write-Host "Ollama model created. Current models:"
ollama list
Write-Host "Next test command: .\scripts\run_ollama_test_realistic_8gb_10000.ps1"
