#!/usr/bin/env bash
# Install the same AMD SDK used for release builds into a new user-owned directory.
set -euo pipefail
dest=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}
if [[ -e $dest || -L $dest ]]; then
    echo "Refusing to overwrite $dest. Set MAAVO_ROCM to a new directory." >&2
    exit 1
fi
dest=$(realpath -m "$dest")
mkdir -p "$(dirname "$dest")"
tmp=$(mktemp -d "$dest.tmp.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
curl -fSL --retry 3 -o sdk.whl \
    https://repo.amd.com/rocm/whl/gfx110X-all/rocm_sdk_core-7.13.0-py3-none-linux_x86_64.whl
echo '6d58cb812e02228c428f9ea71b6685d21add3c56a2b22c9ec99d0e47d7633ac4  sdk.whl' | sha256sum -c -
unzip -q sdk.whl '_rocm_sdk_core/*'
test -x _rocm_sdk_core/bin/hipcc
test -s _rocm_sdk_core/lib/libamdhip64.so.7
mv -T _rocm_sdk_core "$dest"
echo "Installed ROCm SDK in $dest"
