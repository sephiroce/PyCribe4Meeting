#!/usr/bin/env bash
set -euo pipefail

[[ "${MSYSTEM:-}" == UCRT64 ]] || { echo 'Use packaging/build-windows.ps1 on Windows.' >&2; exit 1; }

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cache="$root/.build/windows"
dist="$root/dist"
archive="$cache/python-windows-x64.tar.gz"
runtime_url='https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.11.18%2B20261124-x86_64-pc-windows-msvc-install_only.tar.gz'
runtime_sha='3e4a35e3c238e5090d36bf95c041d9052bc82d6e298cb912ba7f70f6c66cf81a'
installer='PyCribe4Meeting-Setup-x64.exe'
version="$(tr -d '\r' < "$root/VERSION")"
kenlm="$root/.build/kenlm/windows-dist"

[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo 'Invalid installer version.' >&2; exit 1; }
if [[ "${GITHUB_REF_TYPE:-}" == tag && "${GITHUB_REF_NAME:-}" != "v$version" ]]; then
    echo 'The release tag does not match VERSION.' >&2
    exit 1
fi

mkdir -p -- "$cache" "$dist"

valid_runtime() {
    printf '%s  %s\n' "$runtime_sha" "$1" | sha256sum --check --status
}

if ! valid_runtime "$archive" 2>/dev/null; then
    partial="$(mktemp -- "$cache/python.XXXXXXXX")"
    trap 'rm -f -- "$partial"' EXIT
    curl --fail --location --silent --show-error --retry 3 "$runtime_url" --output "$partial"
    valid_runtime "$partial" || { echo 'Python runtime checksum mismatch.' >&2; exit 1; }
    mv -- "$partial" "$archive"
fi

bash "$root/packaging/build-kenlm.sh"
NSISDIR="$(cygpath -w "$MINGW_PREFIX/share/nsis")" MSYS2_ARG_CONV_EXCL='*' \
    makensis.exe /WX /INPUTCHARSET UTF8 "/DSOURCE_DIR=$(cygpath -w "$root")" \
    "/DPYTHON_ARCHIVE=$(cygpath -w "$archive")" "/DKENLM_DIST=$(cygpath -w "$kenlm")" \
    "/DOUTPUT_EXE=$(cygpath -w "$dist/$installer")" "/DPRODUCT_VERSION=$version" \
    "$(cygpath -w "$root/packaging/windows.nsi")"
(cd -- "$dist" && sha256sum "$installer" > "$installer.sha256")
printf 'Installer: %s\n' "$dist/$installer"
