#!/usr/bin/env bash
# Refuse to commit/push/send when another Claude process runs the same session id (a resumed duplicate once pushed
# and mailed in parallel).  Used by .git/hooks/pre-commit and pre-push; call it before `session-bridge.mjs send` too.
# Needs CLAUDE_CODE_SESSION_ID (set by Claude Code); without it the check is skipped.  SKIP_SINGLE_WRITER=1 overrides.
LOG="${SINGLE_WRITER_LOG:-$HOME/.local/state/dsv41/single_writer.log}"; mkdir -p "$(dirname "$LOG")"
log() { echo "$(date -u +%FT%TZ) $1 session=${CLAUDE_CODE_SESSION_ID:-none} me=${CLAUDE_PID:-0} caller=${GIT_REFLOG_ACTION:-${SW_CALLER:-manual}} cwd=$PWD" >> "$LOG"; }
if [ "${SKIP_SINGLE_WRITER:-0}" = 1 ]; then log "SKIPPED(override)"; exit 0; fi
sid="${CLAUDE_CODE_SESSION_ID:-}"; [ -n "$sid" ] || { log "SKIPPED(no session id)"; exit 0; }
me="${CLAUDE_PID:-0}"
others=$(pgrep -f -- "claude.*--resume $sid" | grep -v -x "$me" | while read p; do
    # ignore the wrapper shells (bash -c ...) and ourselves/ancestors
    case "$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)" in claude*) echo "$p";; esac
done)
if [ -n "$others" ]; then
    echo "single-writer: another process runs session $sid (pid $(echo $others | tr '\n' ' ')); stop it or set SKIP_SINGLE_WRITER=1" >&2
    log "BLOCKED others=$(echo $others | tr '\n' ',')"; exit 1
fi
log "OK"
