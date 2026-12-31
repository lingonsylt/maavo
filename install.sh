#!/bin/sh
# Install maavo for the current user. No root, nothing outside the home folder (or --models DIR).
#   curl -fsSL https://raw.githubusercontent.com/lingonsylt/maavo/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/lingonsylt/maavo/main/install.sh | sh -s -- --with-model
# Options:
#   --with-model     download the model too (34.5 GB) without asking
#   --no-model       do not download the model and do not ask
#   --models DIR     keep the model files in DIR (default ~/.local/share/maavo/models)
#   --version TAG    a given release, e.g. v0.1.0-rc.3 (default: the newest stable one, else the newest prerelease)
#   --from FILE      install a release .tar.gz from the disk instead of downloading one
#   --check          only check this computer
#   --force          install on a gfx1101 card other than the RX 7800 XT (untested)
# Safe to run again: it updates maavo, continues an interrupted model download and skips what is already there.
# POSIX sh on purpose, so that it works with both "| sh" and "| bash".
set -eu

repo=lingonsylt/maavo
root=$HOME/.local/share/maavo
bin=$HOME/.local/bin
sdk=$HOME/.local/opt/rocm-sdk-7.13          # the default of serve.sh and install-rocm.sh
suffix=linux-x86_64-znver4-gfx1101
# The default UD-IQ4_XS setup pins 17072 MiB of experts with the Q4_K draft block
# and a 417177600-byte output matrix before the 4 GiB headroom check in engine_open.cpp.
pinned_mib=$((17072 + (417177600 + 1048575) / 1048576))

# The exact files the engine was tested with: sha256, bytes, revision, path. Upstream replaced the first shard later under the same name,
# so the revision matters. mtp: updated draft block (faster decode). mmproj: image input.
hf=unsloth/Qwen4-35B-A3B-GGUF
model_files='
513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c 20516282464 85a51187d937d87d799be9a10fa30732ee31432c UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 11520258240 85a51187d937d87d799be9a10fa30732ee31432c UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
7f8c0bb48b83d2cb25bc97d1106c6d751a8be588ef8dd4a109b18b15e86e33aa 1578429920 3260a77d6f04ad2a5b227b1915b6a1d148140fad MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf
db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e 902822144 85a51187d937d87d799be9a10fa30732ee31432c mmproj-BF16.gguf
'

say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'maavo install: %s\n' "$*" >&2; exit 1; }
problem() { printf '  - %s\n' "$*" >&2; problems=$((problems + 1)); }
size_of() { stat -Lc %s "$1" 2>/dev/null || echo 0; }
free_mib() { df -Pk "$1" | awk 'NR == 2 { print int($4 / 1024) }'; }
meminfo() { awk -v k="$1:" '$1 == k { print int($2 / 1024) }' /proc/meminfo; }

check_computer() {
    problems=0
    if [ "$(uname -s)" != Linux ]; then die "maavo runs on Linux only (this is $(uname -s)). The Windows port is not finished."; fi
    [ "$(uname -m)" = x86_64 ] || die "maavo needs an x86-64 processor (this is $(uname -m))."
    [ "$(id -u)" != 0 ] || die "run this as your normal user, without sudo: maavo is installed in your home folder."
    say "Checking this computer..."

    for t in bash curl tar gzip unzip sha256sum awk flock; do
        command -v "$t" >/dev/null 2>&1 || problem "the program '$t' is missing. Install it with your package manager (flock is in util-linux)."
    done

    # The programs are compiled for Zen 4 and stop with "illegal instruction" on a processor without these.
    flags=" $(sed -n 's/^flags[^:]*: *//p' /proc/cpuinfo | head -n 1) "
    missing=''
    for f in avx512f avx512dq avx512bw avx512vl avx512ifma avx512vbmi avx512_vbmi2 avx512_vnni avx512_bitalg avx512_vpopcntdq avx512_bf16 sse4a; do
        case $flags in *" $f "*) ;; *) missing="$missing $f" ;; esac
    done
    if [ -n "$missing" ]; then
        problem "the processor is not supported: maavo needs AMD Zen 4 or newer (Ryzen 7000 or later). Missing:$missing"
    fi

    # KFD names each GPU as major * 10000 + minor * 100 + stepping: 110001 is gfx1101.
    seen='' simds=''
    for p in /sys/class/kfd/kfd/topology/nodes/*/properties; do
        [ -r "$p" ] || continue
        v=$(awk '$1 == "gfx_target_version" { print $2 }' "$p" 2>/dev/null || true)
        [ "${v:-0}" -gt 0 ] || continue
        seen="$seen $(printf 'gfx%d%x%x' $((v / 10000)) $((v / 100 % 100)) $((v % 100)))"
        [ "$v" != 110001 ] || simds=$(awk '$1 == "simd_count" { print $2 }' "$p")
    done
    if [ -z "$simds" ]; then
        problem "no Radeon RX 7800 XT (gfx1101) found. AMD GPUs the driver reports:${seen:- none}"
    else
        if [ "$simds" != 120 ] && [ "$force" = 0 ]; then
            problem "this gfx1101 card has $((simds / 2)) compute units; maavo is built for and tested on the RX 7800 XT (60, 16 GB) only. Add --force to install anyway."
        fi
        if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
            problem "you have no access to /dev/kfd. Run 'sudo usermod -aG render,video $(id -un)', then log out and in again."
        fi
    fi

    total=$(meminfo MemTotal)
    if [ "$total" -lt $((pinned_mib + 4096)) ]; then
        problem "$total MiB of RAM is too little: the engine needs $((pinned_mib + 4096)) MiB available. A computer with 32 GB works."
    fi
    [ "$problems" = 0 ] || die "not possible yet: see the $problems point(s) above. Nothing was installed."

    avail=$(meminfo MemAvailable)
    if [ "$avail" -lt $((pinned_mib + 4096)) ]; then
        warn "only $avail MiB of RAM is available right now. Close programs before starting maavo: it needs $((pinned_mib + 4096)) MiB."
    fi
    if ! systemctl --user show-environment >/dev/null 2>&1; then
        warn "no systemd user session: the 'maavo' command will not work here, use $root/current/serve.sh instead."
    fi
    say "OK: this computer can run maavo."
}

pick_version() {   # sets version
    [ -z "$version" ] || return 0
    # GitHub sends /releases/latest to /releases/tag/TAG, or to /releases when there is no stable release.
    url=$(curl -fsSL --retry 3 -o /dev/null -w '%{url_effective}' "https://github.com/$repo/releases/latest" 2>/dev/null || true)
    case $url in */releases/tag/*) version=${url##*/}; return 0 ;; esac
    version=$(curl -fsSL --retry 3 "https://api.github.com/repos/$repo/releases?per_page=1" 2>/dev/null | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n 1)
    if [ -z "$version" ] && command -v gh >/dev/null 2>&1; then   # a private repository, for people with access
        version=$(gh api "repos/$repo/releases?per_page=1" --jq '.[0].tag_name' 2>/dev/null || true)
    fi
    [ -n "$version" ] || die "unavailable: no release found at https://github.com/$repo/releases (no network, or the repository is private and 'gh' is not logged in)"
    say "There is no stable release yet. Using the newest prerelease."
}

fetch_release() {   # sets archive
    if [ -n "$from" ]; then
        [ -r "$from" ] || die "cannot read $from"
        archive=$from
        return 0
    fi
    pick_version
    case $version in *[!A-Za-z0-9._-]*) die "'$version' is not a release name" ;; esac
    name=maavo-$version-$suffix.tar.gz
    archive=$tmp/$name
    say "Downloading maavo $version..."
    base=https://github.com/$repo/releases/download/$version
    if ! { curl -fsSL --retry 3 -o "$tmp/SHA256SUMS" "$base/SHA256SUMS" && curl -fL --progress-bar --retry 3 -o "$archive" "$base/$name"; } 2>"$tmp/curl.log"; then
        if ! command -v gh >/dev/null 2>&1 ||
            ! gh release download "$version" -R "$repo" -D "$tmp" --clobber -p SHA256SUMS -p "$name" 2>>"$tmp/curl.log"; then
            cat "$tmp/curl.log" >&2
            die "unavailable: could not download $base/$name"
        fi
    fi
    grep -F "  $name" "$tmp/SHA256SUMS" >"$tmp/sum" || die "SHA256SUMS of $version does not list $name"
    (cd "$tmp" && sha256sum -c sum >/dev/null) || die "the download is damaged (checksum does not match). Run this again."
}

install_release() {   # sets dir
    mkdir "$tmp/unpacked"
    tar -xzf "$archive" -C "$tmp/unpacked"
    pkg=''
    for d in "$tmp"/unpacked/maavo-*; do pkg=$d; done
    [ -x "$pkg/maavo-server" ] || die "$archive is not a maavo release"
    [ -x "$pkg/scripts/maavo.sh" ] || die "$(basename "$pkg") is older than this installer. Choose a newer --version, or follow the README.md inside that download."
    mkdir -p "$root/versions"
    dir=$root/versions/$(basename "$pkg")
    if [ -e "$dir" ] && cmp -s "$dir/maavo-server" "$pkg/maavo-server" && cmp -s "$dir/BUILD.txt" "$pkg/BUILD.txt"; then
        say "$(basename "$pkg") is already installed."
    else
        if [ -e "$dir" ]; then mv "$dir" "$tmp/replaced"; fi   # a running server keeps its open files
        mv "$pkg" "$dir"
    fi
}

install_runtime() {
    if [ -r "$sdk/lib/libamdhip64.so.7" ]; then
        say "AMD ROCm runtime: already in $sdk"
    else
        [ ! -e "$sdk" ] || die "$sdk exists but has no lib/libamdhip64.so.7. Move it away and run this again."
        mkdir -p "$(dirname "$sdk")"
        [ "$(free_mib "$(dirname "$sdk")")" -ge 2560 ] || die "the AMD ROCm runtime needs 2.5 GiB of free space in $(dirname "$sdk")"
        say "Downloading the AMD ROCm runtime (414 MB, 1.5 GB on the disk)..."
        env -u MAAVO_ROCM "$dir/install-rocm.sh"
    fi
    # Does the program start on this Linux? It finds an old C/C++ library or a missing one before the first real start.
    LD_LIBRARY_PATH=$sdk/lib "$dir/maavo-server" --help >"$tmp/start.log" 2>&1 || true   # --help ends with status 2
    if ! grep -q '^usage: maavo-server' "$tmp/start.log"; then
        LD_LIBRARY_PATH=$sdk/lib ldd "$dir/maavo-server" 2>&1 | grep -F 'not found' >&2 || cat "$tmp/start.log" >&2
        die "maavo-server does not start on this system (see above). If libatomic.so.1 is not found, install the package libatomic1 (Debian, Ubuntu) or libatomic (Fedora) and run this again. It also needs glibc 2.38 and libstdc++ from GCC 13 or newer: Ubuntu 24.04, Debian 13, Fedora 39 or a rolling distribution."
    fi
}

link_command() {   # sets cmd
    ln -sfn "$dir" "$root/current"
    mkdir -p "$bin"
    cmd=maavo
    target=$root/current/scripts/maavo.sh
    if [ -L "$bin/maavo" ] && [ "$(readlink "$bin/maavo")" = "$target" ]; then :
    elif [ -e "$bin/maavo" ] || [ -L "$bin/maavo" ]; then
        warn "$bin/maavo already exists and is not from this installer, so it was left alone."
        cmd=$target
    else
        ln -s "$target" "$bin/maavo"
    fi
    if [ "$cmd" = maavo ]; then
        case :$PATH: in *":$bin:"*) ;; *) warn "$bin is not in your PATH. Add it, or type $bin/maavo."; cmd=$bin/maavo ;; esac
    fi
}

place_models() {
    if [ -n "$models" ]; then
        mkdir -p "$models"
        models=$(cd "$models" && pwd -P)
        if [ -e "$root/models" ] || [ -L "$root/models" ]; then
            [ "$(readlink -f "$root/models")" = "$models" ] || die "the model folder is already $(readlink -f "$root/models"). Move it to $models yourself, or leave out --models."
        else
            ln -s "$models" "$root/models"
        fi
    fi
    mkdir -p "$root/models"
}

find_models() {   # links files that Hugging Face tools already downloaded; sets todo_mib and have_model
    todo=0 have_model=1
    cache=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--$(echo "$hf" | sed 's|/|--|')/blobs
    while read -r sha bytes rev path; do
        [ -n "$sha" ] || continue
        f=$root/models/$(basename "$path")
        [ "$(size_of "$f")" != "$bytes" ] || continue
        if [ "$(size_of "$cache/$sha")" = "$bytes" ]; then   # the cache names files by their sha256
            ln -sfn "$cache/$sha" "$f"
            say "Using $(basename "$path") from the Hugging Face cache."
            continue
        fi
        have_model=0
        todo=$((todo + bytes - $(size_of "$f.part")))
    done <<EOF
$model_files
EOF
    todo_mib=$((todo / 1048576))
}

want_model() {
    case $with_model in yes) return 0 ;; no) return 1 ;; esac
    if ! (: </dev/tty) 2>/dev/null; then return 1; fi
    printf 'Download the model Qwen4-35B-A3B UD-IQ4_XS now? %s MiB from Hugging Face (Apache 2.0 license). [y/N] ' "$todo_mib" >/dev/tty
    read -r answer </dev/tty || return 1
    case $answer in [yY]*) return 0 ;; esac
    return 1
}

fetch_models() {
    [ "$(free_mib "$root/models")" -ge $((todo_mib + 1024)) ] ||
        die "the model needs $((todo_mib + 1024)) MiB of free space, $(readlink -f "$root/models") has $(free_mib "$root/models") MiB. Use --models DIR for another disk."
    while read -r sha bytes rev path; do
        [ -n "$sha" ] || continue
        f=$root/models/$(basename "$path")
        [ "$(size_of "$f")" != "$bytes" ] || continue
        say "Downloading $(basename "$path") ($((bytes / 1048576)) MiB)..."
        if [ "$(size_of "$f.part")" != "$bytes" ]; then
            curl -fL --progress-bar --retry 5 -C - -o "$f.part" "https://huggingface.co/$hf/resolve/$rev/$path" </dev/null ||
                die "the download stopped. Run this again: it continues where it stopped."
        fi
        say "Checking $(basename "$path")..."
        if [ "$(sha256sum "$f.part" | cut -d' ' -f1)" != "$sha" ]; then
            rm -f "$f.part"
            die "$(basename "$path") is damaged (checksum does not match) and was deleted. Run this again."
        fi
        mv -f "$f.part" "$f"
    done <<EOF
$model_files
EOF
    have_model=1
}

usage() {
    cat <<EOF
Installs maavo for the current user, without root.
  --with-model   download the model too (34.5 GB) without asking
  --no-model     do not download the model and do not ask
  --models DIR   keep the model files in DIR (default ~/.local/share/maavo/models)
  --version TAG  a given release (default: the newest stable one, else the newest prerelease)
  --from FILE    install a release .tar.gz from the disk
  --check        only check this computer
  --force        install on a gfx1101 card other than the RX 7800 XT (untested)
EOF
}

main() {
    with_model=ask models='' version='' from='' check=0 force=0
    while [ $# -gt 0 ]; do
        case $1 in
            --with-model) with_model=yes ;;
            --no-model) with_model=no ;;
            --models | --version | --from)
                [ $# -ge 2 ] || die "$1 needs a value"
                case $1 in --models) models=$2 ;; --version) version=$2 ;; --from) from=$2 ;; esac
                shift ;;
            --check) check=1 ;;
            --force) force=1 ;;
            -h | --help) usage; exit 0 ;;
            *) usage >&2; die "unknown option '$1'" ;;
        esac
        shift
    done

    check_computer
    [ "$check" = 0 ] || exit 0

    # Next to the target, so that the last step is a rename on the same disk (and /tmp may be RAM).
    mkdir -p "$root"
    tmp=$(mktemp -d "$root/.install.XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    trap 'exit 130' INT TERM HUP
    fetch_release
    install_release
    install_runtime
    link_command
    place_models
    find_models
    if [ "$have_model" = 0 ] && want_model; then fetch_models; fi

    say ""
    say "Installed $(basename "$dir")."
    if [ "$have_model" = 1 ]; then
        say "Start:  $cmd start      (stop: $cmd stop, help: $cmd help)"
        say "Then point OpenAI clients at http://127.0.0.1:8081/v1, or Anthropic clients at http://127.0.0.1:8081. Model name: auto. Any API key."
        say "If maavo is running already, '$cmd restart' switches to this version."
    else
        say "The model is not downloaded yet ($todo_mib MiB). Run the installer again with --with-model to get it."
    fi
}

# On the last line, so that a download that breaks off runs nothing.
main "$@"
