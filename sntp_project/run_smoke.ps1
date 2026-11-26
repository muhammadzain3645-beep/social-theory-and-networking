$ErrorActionPreference = "Stop"

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "run_experiment.py"
$workspace = Split-Path -Parent $PSScriptRoot
$data = Join-Path $workspace "FakeNews_n_InfluentialNodesDetector-main\data"

& $python $script --data-dir $data --smoke
exit $LASTEXITCODE
