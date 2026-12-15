#!/usr/bin/env bash
# Keeps maavo builds at the lowest CPU and I/O priority, so GPU timing runs are not starved by compile jobs.
# Every 2 s: this user's compiler, linker and build-tool processes whose working directory is in the maavo tree or a linked worktree at startup
# get nice 19 and the idle I/O class. Raising one's own processes' niceness needs no root. Stop: systemctl --user stop maavo-nicer
#   systemd-run --user --unit=maavo-nicer --collect scripts/nice_builds.sh
pat='^(cc1plus|cc1|clang|clang-[0-9]+|clang\+\+|ld|ld\.lld|lld|ninja|make|gmake|cmake|c\+\+|g\+\+|gcc|ar|ranlib|hipcc|as|llvm-[a-z-]+|amdgpu-[a-z-]+)$'
# Only match directories belonging to registered checkouts of this repository.
roots=()
while IFS= read -r -d '' field; do
  [[ $field == 'worktree '* ]] && roots+=("${field#worktree }")
done < <(git -C "$(dirname "$0")" worktree list --porcelain -z)
if (( ! ${#roots[@]} )); then
  echo "unavailable: cannot determine maavo worktrees" >&2
  exit 1
fi
while true; do
  for p in /proc/[0-9]*; do
    [ -O "$p" ] || continue
    read -r comm < "$p/comm" 2>/dev/null || continue
    [[ $comm =~ $pat ]] || continue
    cwd=$(readlink "$p/cwd" 2>/dev/null) || continue
    ok=0; for r in "${roots[@]}"; do [[ $cwd == "$r" || $cwd == "$r/"* ]] && ok=1; done
    [ $ok = 1 ] || continue
    read -r -a st < "$p/stat" 2>/dev/null || continue
    [ "${st[18]}" = 19 ] && continue
    pid=${p#/proc/}
    renice -n 19 -p "$pid" >/dev/null 2>&1; ionice -c 3 -p "$pid" >/dev/null 2>&1
  done
  sleep 2
done
