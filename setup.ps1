param([switch]$CpuOnly)
$ErrorActionPreference = "Stop"

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE."
    }
}

Push-Location $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) {
        Invoke-Checked "py" @("-3.11", "-I", "-m", "venv", ".venv")
    }
    $installArgs = @("-I", "-X", "utf8", "scripts/install.py")
    if ($CpuOnly) {
        $installArgs += "--cpu-only"
    }
    Invoke-Checked $python $installArgs
} finally {
    Pop-Location
}
