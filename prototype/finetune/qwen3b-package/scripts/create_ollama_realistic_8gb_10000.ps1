# Fixed Ollama creator for KYC Qwen2.5 3B realistic 8 GB run.
# This version keeps llama.cpp converter packages inside a local converter venv
# so it DOES NOT replace your main GPU PyTorch / Transformers training stack.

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
$ConverterVenv = Join-Path $ToolsDir "gguf_converter_venv"
$ConverterPython = Join-Path $ConverterVenv "Scripts\python.exe"

Write-Host "Working folder: $ProjectRoot"
Write-Host "Ollama model name: $OllamaModelName"
Write-Host "Run name: $RunName"
Write-Host ""
Write-Host "Important: this fixed script uses a local converter environment only."
Write-Host "It will not install llama.cpp requirements into your main Python."
Write-Host ""

if (!(Test-Path $MergedDir)) {
    throw "Merged model folder not found: $MergedDir. Run .\scripts\run_merge_realistic_8gb_10000.ps1 first."
}

# Download llama.cpp converter if missing.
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

# Patch tokenizer_config.json for Qwen tokenizer compatibility with the converter's Transformers version.
# Some Transformers 5.x saved tokenizer configs contain extra_special_tokens as a list.
# Transformers 4.57.x expects a mapping there and can fail with: 'list' object has no attribute 'keys'.
$TokenizerConfig = Join-Path $MergedDir "tokenizer_config.json"
if (Test-Path $TokenizerConfig) {
    Write-Host "Checking tokenizer_config.json compatibility..."
    $env:KYC_TOKENIZER_CONFIG_PATH = $TokenizerConfig
    $PatchCode = @'
import json, os, pathlib, shutil, time
path = pathlib.Path(os.environ["KYC_TOKENIZER_CONFIG_PATH"])
data = json.loads(path.read_text(encoding="utf-8"))
changed = False
if isinstance(data.get("extra_special_tokens", None), list):
    backup = path.with_suffix(path.suffix + ".backup_before_ollama_fix")
    if not backup.exists():
        shutil.copy2(path, backup)
    data["extra_special_tokens"] = {}
    changed = True
if changed:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Patched tokenizer_config.json: extra_special_tokens list -> object")
else:
    print("Tokenizer config already compatible")
'@
    $PatchCode | python -
    if ($LASTEXITCODE -ne 0) { throw "Tokenizer config compatibility patch failed." }
    Remove-Item Env:\KYC_TOKENIZER_CONFIG_PATH -ErrorAction SilentlyContinue
}
else {
    Write-Warning "tokenizer_config.json was not found in merged model folder. Continuing anyway."
}

# Create isolated converter venv.
if (!(Test-Path $ConverterPython)) {
    Write-Host "Creating local GGUF converter environment: $ConverterVenv"
    python -m venv $ConverterVenv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create converter venv." }
}

Write-Host "Installing converter packages into local converter environment..."
& $ConverterPython -m pip install --upgrade pip wheel setuptools
if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip inside converter venv." }

# Torch CPU is installed only inside the converter venv. This avoids breaking main GPU PyTorch.
& $ConverterPython -m pip install "torch==2.11.0+cpu" --index-url "https://download.pytorch.org/whl/cpu"
if ($LASTEXITCODE -ne 0) { throw "Failed to install CPU torch inside converter venv." }

& $ConverterPython -m pip install "numpy~=1.26.4" "protobuf<5.0.0,>=4.21.0" "sentencepiece<0.3.0,>=0.1.98" "gguf>=0.19.0" "transformers==4.57.6" "safetensors>=0.4.3" "tqdm" "huggingface-hub<1.0,>=0.34.0"
if ($LASTEXITCODE -ne 0) { throw "Failed to install converter Python packages." }

# Always rebuild GGUF because the previous failed conversion may have left a partial file.
if (Test-Path $GgufPath) {
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $BadPath = "$GgufPath.bad_$Stamp"
    Write-Host "Existing GGUF found. Moving old file to: $BadPath"
    Move-Item $GgufPath $BadPath -Force
}

Write-Host "Converting merged Hugging Face model to F16 GGUF..."
& $ConverterPython $ConvertScript $MergedDir --outfile $GgufPath --outtype f16
if ($LASTEXITCODE -ne 0) { throw "GGUF conversion failed with exit code $LASTEXITCODE" }

if (!(Test-Path $GgufPath)) {
    throw "Conversion finished but GGUF was not found: $GgufPath"
}

$GgufSizeGB = [math]::Round((Get-Item $GgufPath).Length / 1GB, 2)
Write-Host "GGUF created: $GgufPath ($GgufSizeGB GB)"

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

Write-Host ""
Write-Host "Ollama model created successfully. Current models:"
ollama list
Write-Host ""
Write-Host "Next command: .\scripts\run_ollama_test_realistic_8gb_10000.ps1"
