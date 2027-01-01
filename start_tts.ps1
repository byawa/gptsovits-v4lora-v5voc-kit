$ErrorActionPreference = "Stop"

$Root = $PSScriptRoot
$ServerScript = Join-Path $Root "tts_api_server.py"

$Candidates = @(
    (Join-Path $Root "gptsovits\Scripts\python.exe"),
    (Join-Path $Root ".venv\Scripts\python.exe"),
    (Join-Path $Root "venv\Scripts\python.exe")
)
$VenvPython = $Candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $VenvPython) {
    $VenvPython = "python"
}
if (-not (Test-Path -LiteralPath $ServerScript)) {
    throw "Server script not found: $ServerScript"
}

$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
$env:CUDAGraph = "0"
$env:PYTHONUTF8 = "1"
if (-not $env:TTS_AUTO_OPEN_BROWSER) {
    $env:TTS_AUTO_OPEN_BROWSER = "1"
}

$Port = if ($env:TTS_PORT) { $env:TTS_PORT } else { "9880" }
Write-Host "Starting Multi-Character TTS API Server at http://127.0.0.1:$Port ..." -ForegroundColor Cyan
Write-Host "Using Python: $VenvPython" -ForegroundColor DarkGray
Write-Host "Browser will open automatically once /health returns 200 OK." -ForegroundColor DarkGray
Write-Host "Press Ctrl+C to stop." -ForegroundColor DarkGray

& $VenvPython $ServerScript
