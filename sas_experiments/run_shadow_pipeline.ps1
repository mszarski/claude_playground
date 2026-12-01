# Cross-platform Windows PowerShell launcher for the Physics-Grounded SAS Shadow-Prompt Pipeline
# Usage:
#   $env:HF_TOKEN = "hf_..."
#   .\sas_experiments\run_shadow_pipeline.ps1 --input my_sonar.tif --profile sas_atr --save-overlays

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = if ($env:SAS_VENV_DIR) { $env:SAS_VENV_DIR } else { Join-Path $ScriptDir ".venv" }
$Py = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $Py)) {
    Write-Host "[SAS Shadow Pipeline] Creating Python virtual environment at $VenvDir..."
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv $VenvDir
        uv pip install --python $Py -r (Join-Path $ScriptDir "requirements-portable.txt")
    } else {
        python -m venv $VenvDir
        & $Py -m pip install --upgrade pip
        & $Py -m pip install -r (Join-Path $ScriptDir "requirements-portable.txt")
    }
}

& $Py (Join-Path $ScriptDir "scripts\run_shadow_pipeline.py") @args
