#!/usr/bin/env bash
# Reproduce the llama.cpp builds of the baseline under ref/ (user-level only, no system install, at most 4 jobs).
# usage: build_llamacpp.sh [--dry-run]     (builds both trees; run once, outputs are git-ignored)
# What it records: the exact commands used for ref/BUILD_INFO.md. Source = a copy of ~/.unsloth/llama.cpp (Unsloth
# fork, build number 13042, commit 68f578885) without its build directory.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[ "${1:-}" = "--dry-run" ] && DRY_RUN=1
REF="$REPO_ROOT/ref"; SRC="$REF/llama.cpp"; D="$REF/deps"
CORE=$(ls -d "$HOME"/.cache/uv/archive-v0/*/_rocm_sdk_core | head -1)
LIBS=$(ls -d "$HOME"/.cache/uv/archive-v0/*/_rocm_sdk_libraries_gfx110X_all | head -1)
R="$D/rocm-root"
TARGETS="llama-bench llama-perplexity llama-completion llama-tokenize llama-batched-bench"
COMMON=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_NUMBER=13042 -DLLAMA_BUILD_COMMIT=68f578885)

# 0. sources and user-level SDK shims (all under ref/, nothing installed system-wide)
run mkdir -p "$D"
[ -d "$SRC" ] || run rsync -a --exclude=/build --exclude=/llama-quantize --exclude=/llama-server --exclude=.git "$HOME/.unsloth/llama.cpp/" "$SRC/"
[ -d "$D/vulkan-headers" ] || run git clone --depth 1 --branch v1.4.363 https://github.com/KhronosGroup/Vulkan-Headers.git "$D/vulkan-headers"
[ -d "$D/spirv-headers" ]  || run git clone --depth 1 https://github.com/KhronosGroup/SPIRV-Headers.git "$D/spirv-headers"
if [ ! -d "$D/spirv-headers-inst" ]; then run cmake -S "$D/spirv-headers" -B "$D/spirv-headers-build" -DCMAKE_INSTALL_PREFIX="$D/spirv-headers-inst"; run cmake --install "$D/spirv-headers-build"; fi
# hipBLAS headers (MIT) for the HIP build: the uv ROCm SDK ships the libraries but no headers or cmake packages
[ -d "$D/rocm-libraries" ] || { run git clone --depth 1 --filter=blob:none --sparse https://github.com/ROCm/rocm-libraries.git "$D/rocm-libraries"
  run git -C "$D/rocm-libraries" sparse-checkout set projects/hipblas/library/include projects/hipblas-common projects/rocblas/library/include; }
echo "NOTE: ref/deps/rocm-shim (hip/hipblas/rocblas cmake configs, hipblas-export.h, hipblas-version.h) and ref/deps/rocm-root"
echo "      (symlink view of the SDK with libamdhip64.so and lib/cmake/hip-lang) were written by hand; see ref/BUILD_INFO.md."

# 1. Vulkan
run cmake -S "$SRC" -B "$SRC/build-vulkan" "${COMMON[@]}" -DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR="$D/vulkan-headers/include" -DCMAKE_PREFIX_PATH="$D/spirv-headers-inst"
run "$BENCH_DIR/build_guard.sh" cmake --build "$SRC/build-vulkan" -j4 --target $TARGETS

# 2. HIP, gfx1101 only, compiler = clang from the uv SDK (through the rocm-root view)
export ROCM_PATH="$R" HIP_PATH="$R" HIPFLAGS="--rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode"
run cmake -S "$SRC" -B "$SRC/build-hip" "${COMMON[@]}" -DGGML_HIP=ON -DGPU_TARGETS=gfx1101 -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" "-DCMAKE_HIP_FLAGS=--rocm-path=$R --rocm-device-lib-path=$R/lib/llvm/amdgcn/bitcode" \
  "-DCMAKE_PREFIX_PATH=$D/rocm-shim;$R" "-DCMAKE_BUILD_RPATH=$CORE/lib;$CORE/lib/llvm/lib;$LIBS/lib"
run "$BENCH_DIR/build_guard.sh" cmake --build "$SRC/build-hip" -j4 --target $TARGETS
