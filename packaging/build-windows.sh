#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cache="$root/.build/windows"
dist="$root/dist"
archive="$cache/python-windows-x64.tar.gz"
runtime_url='https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.11.18%2B20261124-x86_64-pc-windows-msvc-install_only.tar.gz'
runtime_sha='3e4a35e3c238e5090d36bf95c041d9052bc82d6e298cb912ba7f70f6c66cf81a'
installer='PyCribe4Meeting-Setup-x64.exe'
compiler="${MAKENSIS:-makensis}"
version="$(cat "$root/VERSION")"
kenlm="${KENLM_DIST:-$root/.build/kenlm/windows-dist}"

[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo 'Invalid installer version.' >&2; exit 1; }
if [[ "${GITHUB_REF_TYPE:-}" == tag && "${GITHUB_REF_NAME:-}" != "v$version" ]]; then
    echo 'The release tag does not match VERSION.' >&2
    exit 1
fi

command -v "$compiler" >/dev/null || {
    echo 'makensis is required. On Ubuntu install nsis.' >&2
    exit 1
}
test -f "$kenlm/lmplz.exe" || { echo 'Build the Windows KenLM bundle before packaging. See README.md.' >&2; exit 1; }
kenlm="$(cd -- "$kenlm" && pwd)"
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

"$compiler" -WX -INPUTCHARSET UTF8 "-DSOURCE_DIR=$root" "-DPYTHON_ARCHIVE=$archive" \
    "-DKENLM_DIST=$kenlm" "-DOUTPUT_EXE=$dist/$installer" "-DPRODUCT_VERSION=$version" "$root/packaging/windows.nsi"
(cd -- "$dist" && sha256sum "$installer" > "$installer.sha256")
printf 'Installer: %s\n' "$dist/$installer"
