#!/usr/bin/env bash
set -euo pipefail

[[ "${MSYSTEM:-}" == UCRT64 ]] || { echo 'Use packaging/build-windows.ps1 on Windows.' >&2; exit 1; }

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dist="$root/dist"
archive="$root/.build/windows/python-windows-x64.tar.gz"
runtime_sha='3e4a35e3c238e5090d36bf95c041d9052bc82d6e298cb912ba7f70f6c66cf81a'
installer='PyCribe4Meeting-Setup-x64.exe'
version="$(tr -d '\r' < "$root/VERSION")"
kenlm="$root/.build/kenlm/windows-dist"

[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo 'Invalid installer version.' >&2; exit 1; }
if [[ "${GITHUB_REF_TYPE:-}" == tag && "${GITHUB_REF_NAME:-}" != "v$version" ]]; then
    echo 'The release tag does not match VERSION.' >&2
    exit 1
fi

if [[ ! -f "$archive" ]]; then
    printf 'Python archive missing at %s. See README.md for the official download.\n' "$archive" >&2
    exit 1
fi
if ! printf '%s  %s\n' "$runtime_sha" "$archive" | sha256sum --check --status; then
    echo 'Python runtime checksum mismatch. See README.md for the expected archive.' >&2
    exit 1
fi

mkdir -p -- "$dist"
bash "$root/packaging/build-kenlm.sh"
NSISDIR="$(cygpath -w "$MINGW_PREFIX/share/nsis")" MSYS2_ARG_CONV_EXCL='*' \
    makensis.exe /WX /INPUTCHARSET UTF8 "/DSOURCE_DIR=$(cygpath -w "$root")" \
    "/DPYTHON_ARCHIVE=$(cygpath -w "$archive")" "/DKENLM_DIST=$(cygpath -w "$kenlm")" \
    "/DOUTPUT_EXE=$(cygpath -w "$dist/$installer")" "/DPRODUCT_VERSION=$version" \
    "$(cygpath -w "$root/packaging/windows.nsi")"
(cd -- "$dist" && sha256sum "$installer" > "$installer.sha256")
printf 'Installer: %s\n' "$dist/$installer"
