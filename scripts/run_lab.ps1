# Start the ArchSim lab on this computer only (http://127.0.0.1:7862).
# Tabs: 1 edit + judge (needs OPENROUTER_API_KEY in .env and the private case folder),
#       2 expression-level compare (baselines on/off), 3 run records (+ results from Colab).
# Records go to <CaseDir>\lab (private). Colab jobs go to <RunnerDir> (Drive for desktop).
param(
  [string]$CaseDir = "D:\My Drive\ArchSim\private_caselaw\02_images",
  [string]$RunnerDir = "G:\My Drive\archexsim\runner",
  [int]$Port = 7862,
  [switch]$Cpu
)
Set-Location (Split-Path $PSScriptRoot -Parent)
if (Test-Path $CaseDir) { $env:ARCHEXSIM_CASE_DIR = $CaseDir } else { Write-Host "Case folder not found: $CaseDir (tab 1 stays closed; records go to data\lab)" }
if (Test-Path $RunnerDir) { $env:ARCHEXSIM_RUNNER_LOCAL = $RunnerDir } else { Write-Host "Runner folder not found: $RunnerDir (Colab button will say so)" }
$env:PYTHONIOENCODING = "utf-8"
$env:USE_HUB_KERNELS = "0"  # no Hub kernels (fail on Windows)
if (-not (Test-Path .venv)) {
  uv venv --python 3.12 .venv
  if ($Cpu) { uv pip install --python .venv\Scripts\python.exe torch torchvision }
  else { uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126 }
  uv pip install --python .venv\Scripts\python.exe -e ".[poc,scorers]"
}
Start-Process "http://127.0.0.1:$Port"
.venv\Scripts\python.exe apps\lab.py --port $Port
