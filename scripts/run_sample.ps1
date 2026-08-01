$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    py -3.11 -m venv (Join-Path $ProjectRoot ".venv")
    if ($LASTEXITCODE -ne 0) { throw "Không tạo được .venv" }
}

function Assert-LastExitCode {
    if ($LASTEXITCODE -ne 0) { throw "Lệnh Python thất bại với exit code $LASTEXITCODE" }
}

Push-Location $ProjectRoot
try {
    & $Python -m pip install -e ".[dev]" --quiet
    Assert-LastExitCode
    & $Python -m legalir.cli inspect --config configs/smoke.yaml
    Assert-LastExitCode
    & $Python -m legalir.cli cross-validate --config configs/smoke.yaml --folds 4
    Assert-LastExitCode
    & $Python -m legalir.cli train-feature --config configs/smoke.yaml
    Assert-LastExitCode
    & $Python -m legalir.cli evaluate --config configs/smoke.yaml
    Assert-LastExitCode
    & $Python -m legalir.cli predict --config configs/smoke.yaml
    Assert-LastExitCode
    & $Python -m legalir.cli validate --config configs/smoke.yaml --submission submissions/task1/submission.zip
    Assert-LastExitCode
    & $Python -m legalqa.cli inspect --config configs/task2_smoke.yaml
    Assert-LastExitCode
    & $Python -m legalqa.cli evaluate --config configs/task2_smoke.yaml
    Assert-LastExitCode
    & $Python -m legalqa.cli predict --config configs/task2_smoke.yaml
    Assert-LastExitCode
    & $Python -m legalqa.cli validate --config configs/task2_smoke.yaml --submission submissions/task2/submission.zip
    Assert-LastExitCode
    & $Python -m legalqa.cli prepare-sft --config configs/task2_smoke.yaml --output artifacts/task2/sft.jsonl
    Assert-LastExitCode
    & $Python -m pytest -q
    Assert-LastExitCode
}
finally {
    Pop-Location
}
