#!/usr/bin/env bash
# Build, install and look after maavo-dashboard on this PC (Linux; docs/RUNBOOK_dashboard.md).
#   scripts/dashboard.sh install      build, copy to ~/.local/bin, start now and at every boot (user service maavo-dashboard)
#   scripts/dashboard.sh tailnet      serve it over HTTPS to the tailnet on port 8444 (never to the public internet)
#   scripts/dashboard.sh import       add the requests of the maavo-server log to the history (safe to repeat)
#   scripts/dashboard.sh status | logs
#   scripts/dashboard.sh uninstall    stop and remove the service, the program and the tailnet address; the history file stays
set -euo pipefail
root=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
unit=maavo-dashboard
port=8090 https=8444
bin=$HOME/.local/bin/maavo-dashboard
db=${XDG_DATA_HOME:-$HOME/.local/share}/maavo/dashboard.db
unit_file=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$unit.service

die() { echo "dashboard: $*" >&2; exit 1; }
tailnet_name() { tailscale status --json 2>/dev/null | python3 -Ic 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))' 2>/dev/null || true; }
serves_us() { tailscale serve status --json | python3 -Ic 'import json,sys
w = json.load(sys.stdin).get("Web") or {}
h = [v["Handlers"] for k, v in w.items() if k.endswith(":'$https'")]
print("none" if not h else "ours" if h == [{"/": {"Proxy": "http://127.0.0.1:'$port'"}}] else "other")'; }

case ${1:-} in
    install)
        cmake -S "$root" -B "$root/build_dashboard" -DCMAKE_BUILD_TYPE=Release -DMAAVO_GPU=OFF >/dev/null
        nice -n 19 ionice -c 3 cmake --build "$root/build_dashboard" --target maavo-dashboard -j4
        install -Dm755 "$root/build_dashboard/maavo-dashboard" "$bin"
        name=$(tailnet_name)
        [[ $name ]] || echo "No tailnet name found: the page will only open on this PC. Run this again when Tailscale is up."
        mkdir -p "$(dirname "$unit_file")"
        cat > "$unit_file" <<EOF
[Unit]
Description=maavo dashboard (numbers of the running maavo-server)

[Service]
ExecStart=$bin --db $db --port $port --control $root/scripts/maavo.sh${name:+ --allow-host $name}
Restart=on-failure
RestartSec=5
Nice=19
IOSchedulingClass=idle
CPUWeight=1
MemoryMax=128M
NoNewPrivileges=yes

[Install]
WantedBy=default.target
EOF
        systemctl --user daemon-reload
        systemctl --user enable --quiet "$unit"
        systemctl --user restart "$unit"
        for _ in {1..20}; do curl -sf -m 2 "http://127.0.0.1:$port/api/state" >/dev/null && { echo "Running: http://127.0.0.1:$port"; exit 0; }; sleep 0.25; done
        journalctl --user -u "$unit" -n 15 --no-pager -o cat >&2
        die "it did not start (log above)" ;;
    tailnet)
        [[ $(tailnet_name) ]] || die "unavailable: Tailscale is not running"
        case $(serves_us) in
            other) die "tailnet port $https is already used for something else (tailscale serve status)" ;;
            none) tailscale serve --bg --https="$https" "http://127.0.0.1:$port" >/dev/null ;;
        esac
        echo "Tailnet address: https://$(tailnet_name):$https" ;;
    import)
        [[ -x $bin ]] || die "not installed: run 'scripts/dashboard.sh install' first"
        journalctl --user -u maavo-server --no-pager -o short-unix | "$bin" --db "$db" --import-log ;;
    status)
        systemctl --user is-active "$unit" || true
        [[ $(serves_us) != ours ]] || echo "Tailnet address: https://$(tailnet_name):$https" ;;
    logs) exec journalctl --user -u "$unit" -f -n 40 -o cat ;;
    uninstall)
        systemctl --user disable --now "$unit" 2>/dev/null || true
        [[ $(serves_us) != ours ]] || tailscale serve --https="$https" off
        rm -f "$unit_file" "$bin"
        systemctl --user daemon-reload
        echo "Removed. The history is still in $db" ;;
    *) sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; [[ -z ${1:-} || $1 == help || $1 == --help ]] || exit 2 ;;
esac
