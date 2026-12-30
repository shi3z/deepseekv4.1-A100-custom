#!/usr/bin/env bash
# Restrict the inference API port (default 8000) to loopback + tailnet, closing it to LAN / WireGuard / docker.
# usage: restrict_inference_port.sh [--apply | --rollback] [--port 8000]      (no flag = dry run, prints the commands)
# Adds one chain, INFERENCE_GUARD, jumped to from the top of INPUT for that port only; nothing else is touched.
# Rollback removes the jump and the chain.  The previous INPUT rules are saved to ~/.local/state/dsv41/iptables-before.<ts>.
# Needs passwordless sudo.  Does not persist across reboot (re-run, or add to your firewall startup).
set -eu
PORT=8000; MODE=dry
while [ $# -gt 0 ]; do case "$1" in --apply) MODE=apply;; --rollback) MODE=rollback;; --port) PORT="$2"; shift;; esac; shift; done
CH=INFERENCE_GUARD
run() { if [ "$MODE" = dry ]; then echo "+ $*"; else sudo -n "$@"; fi; }
if [ "$MODE" = rollback ]; then
    run iptables -D INPUT -p tcp --dport "$PORT" -j $CH 2>/dev/null || true
    run iptables -F $CH 2>/dev/null || true
    run iptables -X $CH 2>/dev/null || true
    echo "rolled back"; exit 0
fi
if [ "$MODE" = apply ]; then
    mkdir -p ~/.local/state/dsv41; sudo -n iptables-save > ~/.local/state/dsv41/iptables-before.$(date +%s)
fi
if [ "$MODE" = dry ]; then echo "+ iptables -N $CH   (or -F if it exists)"; else sudo -n iptables -N $CH 2>/dev/null || sudo -n iptables -F $CH; fi
run iptables -A $CH -i lo -j RETURN                       # local clients (LiteLLM, this host)
run iptables -A $CH -i tailscale0 -j RETURN               # tailnet clients (already allowed by ts-input)
run iptables -A $CH -j DROP                               # LAN, WireGuard, docker bridges, anything else
if [ "$MODE" = dry ]; then echo "+ iptables -I INPUT 1 -p tcp --dport $PORT -j $CH   (skipped if already present)"
elif ! sudo -n iptables -C INPUT -p tcp --dport "$PORT" -j $CH 2>/dev/null; then sudo -n iptables -I INPUT 1 -p tcp --dport "$PORT" -j $CH; fi
echo "$MODE done for port $PORT"
