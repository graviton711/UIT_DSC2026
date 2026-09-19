param(
    [ValidateSet('prepare', 'start', 'status', 'pull')]
    [string]$Action = 'start'
)

$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$runtimePython = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
$candidatePythons = @(
    $env:LEGALIR_PYTHON,
    $runtimePython,
    (Join-Path $repoRoot '.venv\Scripts\python.exe')
) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }

$pythonExe = $null
foreach ($candidate in $candidatePythons) {
    & $candidate -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 12) else 1)' 2>$null
    if ($LASTEXITCODE -eq 0) {
        $pythonExe = [System.IO.Path]::GetFullPath($candidate)
        break
    }
}
if (-not $pythonExe) {
    throw 'Python 3.12 not found. Set LEGALIR_PYTHON to a valid python.exe.'
}

$projectSitePackages = Join-Path $repoRoot '.venv\Lib\site-packages'
$env:PYTHONPATH = ((Join-Path $repoRoot 'src'), $projectSitePackages) -join ';'
$env:LEGALIR_KAGGLE_PYTHON = $pythonExe
$controller = Join-Path $repoRoot 'scripts\kaggle_cli.py'

$controllerArgs = @(switch ($Action) {
    'prepare' { @('push-dataset', 'd1-c-v40') }
    'start' { @('run-d2-chain') }
    'status' { @('status') }
    'pull' { @('pull-output') }
})

Write-Host "D2 grouped objective Kaggle action: $Action"
Write-Host "Python: $pythonExe"
& $pythonExe $controller @controllerArgs
exit $LASTEXITCODE
