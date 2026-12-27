# Starts Dubline on http://127.0.0.1:8000
#   .\run.ps1          middle quality
#   .\run.ps1 -Full    full quality, much slower
#   .\run.ps1 -Turbo   fastest, lowest quality
# The choice lasts for this start only. The settings of .env.middle, .env.full or .env.turbo are used on top of
# your own .env, which is never changed.
[CmdletBinding()]
param([switch]$Full, [switch]$Turbo)
$ErrorActionPreference = "Stop"
if ($Full -and $Turbo) { throw "Choose either -Full or -Turbo, not both." }
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Runtime = Join-Path $ProjectRoot "vendor\index-tts\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Runtime)) {
    throw "The CUDA runtime is not installed. Run .\setup.ps1 once first."
}
Set-Location -LiteralPath $ProjectRoot
$Quality = if ($Full) { "full" } elseif ($Turbo) { "turbo" } else { "middle" }
$env:PYTHONUTF8 = "1"       # Chinese text in files and logs, whatever the Windows code page
$OldPath, $OldQuality = $env:PATH, $env:DUBLINE_QUALITY
try {
    $env:DUBLINE_QUALITY = $Quality
    $env:PATH = (Join-Path $ProjectRoot "vendor\index-tts\.venv\Lib\site-packages\torch\lib") + ";" + $env:PATH
    Write-Host (Get-Content -LiteralPath ".env.$Quality" -TotalCount 1).TrimStart("# ")
    Write-Host "Open http://127.0.0.1:8000"
    & $Runtime -m uvicorn app.main:app --host 127.0.0.1 --port 8000
}
finally {
    $env:PATH, $env:DUBLINE_QUALITY = $OldPath, $OldQuality
}
