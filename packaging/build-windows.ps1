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
$cache = Join-Path $root ".build\windows"
$msys = Join-Path $cache "msys64"
$bash = Join-Path $msys "usr\bin\bash.exe"
$environment = @{ MSYSTEM = "UCRT64"; MSYS2_PATH_TYPE = "strict"; CHERE_INVOKING = "1" }
$original = @{}
Push-Location $root
try {
    Invoke-Checked "git.exe" @("submodule", "update", "--init", "--", "third_party/kenlm")
    $null = New-Item -ItemType Directory -Path $cache -Force
    if (-not (Test-Path -LiteralPath $bash)) {
        $name = "msys2-base-x86_64-20261120.tar.zst"
        $archive = Join-Path $cache $name
        $url = "https://github.com/msys2/msys2-installer/releases/download/2026-11-20/$name"
        $sha = "adde59fcb53760bd0fd2aa3c3e8da516f03159b771dc62b77c340e4ac187fcdd"
        if (-not (Test-Path -LiteralPath $archive) -or (Get-FileHash -LiteralPath $archive).Hash -ne $sha) {
            Invoke-Checked "curl.exe" @("--fail", "--location", "--silent", "--show-error", "--retry", "3",
                                        $url, "--output", "$archive.partial")
            if ((Get-FileHash -LiteralPath "$archive.partial").Hash -ne $sha) {
                throw "MSYS2 archive checksum mismatch."
            }
            Move-Item -LiteralPath "$archive.partial" -Destination $archive -Force
        }
        $stage = Join-Path $cache ([guid]::NewGuid().ToString("N"))
        $null = New-Item -ItemType Directory -Path $stage
        try {
            Invoke-Checked "tar.exe" @("-xf", $archive, "-C", $stage)
            Move-Item -LiteralPath (Join-Path $stage "msys64") -Destination $msys
        } finally {
            Remove-Item -LiteralPath $stage -Recurse -Force
        }
    }

    foreach ($key in $environment.Keys) {
        $original[$key] = [Environment]::GetEnvironmentVariable($key, "Process")
        [Environment]::SetEnvironmentVariable($key, $environment[$key], "Process")
    }
    $packages = "curl git mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-boost " +
                "mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-nsis"
    Invoke-Checked $bash @("-lc", "pacman -Q $packages >/dev/null 2>&1 || pacman -Syu --noconfirm")
    Invoke-Checked $bash @("-lc", "pacman -Q $packages >/dev/null 2>&1 || pacman -Syu --needed --noconfirm $packages")
    Invoke-Checked $bash @("-lc", "bash packaging/build-windows.sh")
} finally {
    foreach ($key in $original.Keys) {
        [Environment]::SetEnvironmentVariable($key, $original[$key], "Process")
    }
    Pop-Location
}
