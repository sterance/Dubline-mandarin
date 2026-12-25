# Runs this turbo copy on port 8001, using the models already installed in the main Dubline folder.
# -Settings middle or -Settings turbo switches to those settings; without it, your own .env is kept.
param([string]$Models = (Join-Path (Split-Path -Parent $PSScriptRoot) "Dubline\vendor"),
      [ValidateSet("", "turbo", "middle")][string]$Settings = "")
$ErrorActionPreference = "Stop"
$Runtime = Join-Path $Models "index-tts\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Runtime)) {
    throw "No installed models in $Models. Pass the folder: .\run-turbo.ps1 -Models C:\path\to\Dubline\vendor"
}
Set-Location -LiteralPath $PSScriptRoot
if ($Settings -and (Test-Path -LiteralPath ".env")) {
    Move-Item -LiteralPath ".env" -Destination ".env.previous" -Force      # keeps any lines you changed
}
if (-not (Test-Path -LiteralPath ".env")) {
    if (-not $Settings) { $Settings = "turbo" }
    # Absolute paths rather than a link to the folder: deleting this copy can then never touch the models.
    $m = $Models.Replace("\", "/")
    $paths = @(
        "", "# --- where the models are", "INDEXTTS_REPO=$m/index-tts", "WHISPER_CACHE_DIR=$m/whisper",
        "QWEN_ASR_MODEL=$m/qwen3-asr-0.6b-qwen", "QWEN_ASR_ESCALATION_MODEL=$m/qwen3-asr-1.7b-qwen",
        "QWEN_ALIGNER_MODEL=$m/qwen3-forced-aligner-0.6b-qwen", "QWEN_ASR_RUNTIME=$m/pyannote-env",
        "BANDIT_REPO=$m/bandit-v2", "ROFORMER_MODEL_DIR=$m/melband-roformer/melband-roformer-kim-vocals",
        "TRANSLATION_MODEL=$m/hy-mt2-7b/Hy-MT2-7B-Q4_K_M.gguf", "TRANSLATION_QC_MODEL=$m/qwen3-8b/Qwen3-8B-Q4_K_M.gguf",
        "PYANNOTE_MODEL=$m/pyannote-community-1", "PYANNOTE_RUNTIME=$m/pyannote-env",
        "OPENCV_FACE_MODEL_DIR=$m/opencv-face", "SINGING_MODEL_DIR=$m/ced-mini",
        "QWEN_TTS_MODEL=$m/qwen3-tts-1.7b-base", "QWEN_TTS_RUNTIME=$m/qwen-tts-env")
    Set-Content -LiteralPath ".env" -Value ((Get-Content -LiteralPath ".env.$Settings" -Encoding UTF8) + $paths)
}
$env:PYTHONUTF8 = "1"
$env:PATH = (Join-Path $Models "index-tts\.venv\Lib\site-packages\torch\lib") + ";" + $env:PATH
Write-Host (Get-Content -LiteralPath ".env" -TotalCount 1).TrimStart("# ")
Write-Host "Open http://127.0.0.1:8001"
& $Runtime -m uvicorn app.main:app --host 127.0.0.1 --port 8001
