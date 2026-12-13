#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
work="$root/.build/kenlm"
commit='4cb443e60b7bf2c0ddf3c745378f76cb59e254e5'
source_sha='11df4f929b175f0b3bd26be7a5a83b3c17cdefa83baecab0b6e69f77430184ea'
archive="$work/source.tar.gz"
mkdir -p -- "$work"
verified() { printf '%s  %s\n' "$source_sha" "$1" | sha256sum --check --status; }

if ! verified "$archive" 2>/dev/null; then
    partial="$(mktemp -- "$work/source.XXXXXXXX")"
    trap 'rm -f -- "$partial"' EXIT
    curl -fsSL --retry 3 "https://codeload.github.com/kpu/kenlm/tar.gz/$commit" -o "$partial"
    verified "$partial" || { echo 'KenLM source checksum mismatch.' >&2; exit 1; }
    mv -- "$partial" "$archive"
fi

platform=linux
source="$work/kenlm-$commit"
if [[ "${MSYSTEM:-}" == UCRT64 ]]; then
    platform=windows
    source="$work/windows-source"
fi
mkdir -p -- "$source"
tar xf "$archive" --strip-components=1 -C "$source"
options=()
if [[ "$platform" == windows ]]; then
    # Upstream sets Boost's DLL declarations before checking FORCE_STATIC.
    sed -i '0,/^if (WIN32)$/s//if (WIN32 AND NOT FORCE_STATIC)/' "$source/CMakeLists.txt"
    options+=(-DFORCE_STATIC=ON -DCMAKE_POLICY_DEFAULT_CMP0167=NEW)
fi

build="$work/$platform-build"
cmake -S "$source" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DKENLM_MAX_ORDER=6 \
    -DCMAKE_DISABLE_FIND_PACKAGE_ZLIB=ON -DCMAKE_DISABLE_FIND_PACKAGE_BZip2=ON \
    -DCMAKE_DISABLE_FIND_PACKAGE_LibLZMA=ON "${options[@]}" "$@"
cmake --build "$build" --target lmplz --parallel 4

if [[ "$platform" == windows ]]; then
    output="$work/windows-dist"
    mkdir -p -- "$output"
    cp "$build/bin/lmplz.exe" "$output/"
    cp "$source/LICENSE" "$source/COPYING" "$source/COPYING.3" "$source/COPYING.LESSER.3" "$output/"
    cp "$MINGW_PREFIX/share/licenses/boost/LICENSE" "$output/LICENSE-Boost"
    cp "$archive" "$output/kenlm-source.tar.gz"
    cp "$root/packaging/build-kenlm.sh" "$output/build-kenlm.sh"
    strip "$output/lmplz.exe"
fi
