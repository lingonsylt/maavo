#!/usr/bin/env bash
# Run from the repository root with a fresh Release build.
set -euo pipefail
build=${1:?expected build directory}
version=${2:?expected version}
out=${3:?expected output directory}
[[ $version =~ ^[a-zA-Z0-9._-]+$ ]] || exit 2
name=maavo-$version-linux-x86_64-znver4-gfx1101
mkdir -p "$out"
tmp=$(mktemp -d "$out/stage.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
root=$tmp/$name
mkdir -p "$root"/{config,scripts}
for tool in maavo-server maavo-run maavo-inspect maavo-pack maavo-tokenize doctor; do
    install -m755 "$build/$tool" "$root/"
done
for tool in maavo-server maavo-run; do
    # CMake embeds the runner's absolute SDK path. Resolve HIP at launch instead.
    patchelf --remove-rpath "$root/$tool"
    patchelf --print-needed "$root/$tool" | grep -Fx libamdhip64.so.7
    test -z "$(patchelf --print-rpath "$root/$tool")"
done
test "$(stat -c %s config/draft_vocab_corpus.i32)" = 131072
test "$(stat -c %s config/draft_vocab_agent.i32)" = 131072
cp config/{doctor.json,draft_vocab_corpus.i32,draft_vocab_corpus.md,draft_vocab_agent.i32,draft_vocab_agent.md} "$root/config/"
cp scripts/release/setups.tsv "$root/config/"
install -m755 scripts/{gpu_run,memcheck,maavo}.sh "$root/scripts/"
install -m644 scripts/serve_env.sh "$root/scripts/"
install -m755 scripts/release/{serve,install-rocm}.sh "$root/"
cp scripts/release/{README.md,THIRD_PARTY.txt} "$root/"
printf 'Version %s\nCommit %s\n' "$version" "$(git rev-parse HEAD)" > "$root/BUILD.txt"
tar -C "$tmp" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > SHA256SUMS)
