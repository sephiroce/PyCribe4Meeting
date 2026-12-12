$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Run setup.ps1 first."
}

Push-Location $PSScriptRoot
try {
    if ($args.Count -eq 0) {
        & $python -I -X utf8 scripts/launch.py --ui
    } else {
        & $python -I -X utf8 scripts/launch.py @args
    }
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
