param([string]$MsysRoot = "$env:SystemDrive\msys64")

$ErrorActionPreference = "Stop"
if ($env:OS -ne "Windows_NT") {
    throw "Run this script in Windows PowerShell."
}

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program exited with code $LASTEXITCODE."
    }
}

$root = Split-Path -Parent $PSScriptRoot
$bash = Join-Path $MsysRoot "usr\bin\bash.exe"
if (-not (Test-Path -LiteralPath $bash -PathType Leaf)) {
    throw "MSYS2 was not found at $MsysRoot. See the Windows installer build instructions in README.md."
}

$environment = @{ MSYSTEM = "UCRT64"; MSYS2_PATH_TYPE = "strict"; CHERE_INVOKING = "1" }
$original = @{}
Push-Location $root
try {
    foreach ($key in $environment.Keys) {
        $original[$key] = [Environment]::GetEnvironmentVariable($key, "Process")
        [Environment]::SetEnvironmentVariable($key, $environment[$key], "Process")
    }
    $packages = "git mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-boost " +
                "mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-nsis"
    $check = "pacman -Q $packages >/dev/null || { " +
             "echo 'Install the required MSYS2 UCRT64 packages listed in README.md.' >&2; exit 1; }"
    Invoke-Checked $bash @("-lc", $check)
    Invoke-Checked $bash @("-lc", "bash packaging/build-windows.sh")
} finally {
    foreach ($key in $original.Keys) {
        [Environment]::SetEnvironmentVariable($key, $original[$key], "Process")
    }
    Pop-Location
}
