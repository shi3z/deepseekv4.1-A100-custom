#!/usr/bin/env bash
# Refuse to commit/push/send when another Claude process runs the same session id (a resumed duplicate once pushed
# and mailed in parallel).  Used by .git/hooks/pre-commit and pre-push; call it before `session-bridge.mjs send` too.
# Needs CLAUDE_CODE_SESSION_ID (set by Claude Code); without it the check is skipped.  SKIP_SINGLE_WRITER=1 overrides.
[ "${SKIP_SINGLE_WRITER:-0}" = 1 ] && exit 0
sid="${CLAUDE_CODE_SESSION_ID:-}"; [ -n "$sid" ] || exit 0
me="${CLAUDE_PID:-0}"
others=$(pgrep -f -- "claude.*--resume $sid" | grep -v -x "$me" | while read p; do
    # ignore the wrapper shells (bash -c ...) and ourselves/ancestors
    case "$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)" in claude*) echo "$p";; esac
done)
if [ -n "$others" ]; then
    echo "single-writer: another process runs session $sid (pid $(echo $others | tr '\n' ' ')); stop it or set SKIP_SINGLE_WRITER=1" >&2
    exit 1
fi
