#!/usr/bin/env bash
set -euo pipefail

[[ "${MSYSTEM:-}" == UCRT64 ]] || { echo 'Run this script in Windows MSYS2 UCRT64.' >&2; exit 1; }

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
kenlm="$root/third_party/kenlm"
work="$root/.build/kenlm"
revision="$(git -C "$root" rev-parse --verify :third_party/kenlm)"
if [[ ! -f "$kenlm/CMakeLists.txt" || "$(git -C "$kenlm" rev-parse HEAD)" != "$revision" ]]; then
    echo 'Check out the pinned KenLM submodule revision. See README.md.' >&2
    exit 1
fi
archive="$work/source-$revision.tar.gz"
source="$work/windows-source-$revision"
build="$work/windows-build-$revision"
output="$work/windows-dist"
mkdir -p -- "$work"

# Build from the submodule commit and ship the same source with lmplz.
git -C "$kenlm" archive --format=tar.gz --prefix=kenlm/ --output="$archive" "$revision"
mkdir -p -- "$source"
tar xf "$archive" --strip-components=1 -C "$source"
# Upstream sets Boost's DLL declarations before checking FORCE_STATIC.
sed -i '0,/^if (WIN32)$/s//if (WIN32 AND NOT FORCE_STATIC)/' "$source/CMakeLists.txt"
cmake -S "$source" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DKENLM_MAX_ORDER=6 \
    -DCMAKE_DISABLE_FIND_PACKAGE_ZLIB=ON -DCMAKE_DISABLE_FIND_PACKAGE_BZip2=ON \
    -DCMAKE_DISABLE_FIND_PACKAGE_LibLZMA=ON -DFORCE_STATIC=ON -DCMAKE_POLICY_DEFAULT_CMP0167=NEW
cmake --build "$build" --target lmplz --parallel 4

mkdir -p -- "$output"
cp "$build/bin/lmplz.exe" "$output/"
cp "$source/LICENSE" "$source/COPYING" "$source/COPYING.3" "$source/COPYING.LESSER.3" "$output/"
cp "$MINGW_PREFIX/share/licenses/boost/LICENSE" "$output/LICENSE-Boost"
cp "$archive" "$output/kenlm-source.tar.gz"
cp "$root/packaging/build-kenlm.sh" "$output/build-kenlm.sh"
strip "$output/lmplz.exe"
