# Test the realistic 8 GB 10,000-step model through Ollama's local API.

$ErrorActionPreference = "Stop"
$ModelName = "kyc-qwen25-3b-realistic"

$Prompt = @"
Evaluate this sanction list match and provide a structured verdict.

SCREENED FIELDS: FULL_NAME
INPUT VALUE: Karim Al-Nadeem

SANCTION LIST MATCH:
Entity name: Kareem Al Nadim
Best matching name: Kareem Al Nadim
Full name on list: Kareem Al Nadim
Match score: 0.87
Entity score: 0.87
Source list: OFAC

Provide:
VERDICT: [True Hit / False Positive / Needs Review]
CONFIDENCE: [High / Medium / Low]
REASON: [2-3 sentence explanation]
SUMMARY: [Professional paragraph for the compliance officer]
"@

$Body = @{
    model = $ModelName
    prompt = $Prompt
    stream = $false
} | ConvertTo-Json -Depth 5

Write-Host "Testing Ollama model: $ModelName"
$Response = Invoke-RestMethod -Uri "http://localhost:11434/api/generate" -Method Post -Body $Body -ContentType "application/json"
Write-Host ""
Write-Host $Response.response
