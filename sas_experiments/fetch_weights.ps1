# One-command Windows PowerShell weight fetcher for offline / local SAS Shadow Pipeline use.
# Usage:
#   $env:HF_TOKEN = "hf_..."
#   .\sas_experiments\fetch_weights.ps1
#   .\sas_experiments\fetch_weights.ps1 --out-dir D:\models\Mistral-Multimodal-Embed-1B

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = if ($env:SAS_VENV_DIR) { $env:SAS_VENV_DIR } else { Join-Path $ScriptDir ".venv" }
$Py = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $Py)) {
    & (Join-Path $ScriptDir "run_shadow_pipeline.ps1") --list-profiles | Out-Null
}

& $Py (Join-Path $ScriptDir "scripts\fetch_model_weights.py") @args
