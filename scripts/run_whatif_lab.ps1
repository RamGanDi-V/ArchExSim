# Start the what-if lab on this computer only (http://127.0.0.1:7861).
# Needs OPENROUTER_API_KEY in .env next to pyproject.toml, and the private case folder below.
param(
  [string]$CaseDir = "D:\My Drive\ArchSim\private_caselaw\02_images",
  [int]$Port = 7861
)
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:ARCHEXSIM_CASE_DIR = $CaseDir
$env:PYTHONIOENCODING = "utf-8"
if (-not (Test-Path .venv)) { uv venv --python 3.12 .venv; uv pip install --python .venv\Scripts\python.exe -e . }
Start-Process "http://127.0.0.1:$Port"
.venv\Scripts\python.exe apps\whatif_lab.py --port $Port
