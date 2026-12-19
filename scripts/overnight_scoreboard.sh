#!/bin/bash
# Three scoreboard runs (best of 3 each) in the quiet hours, then the goal checker's verdict, committed.
# The timing axes can only settle on a quiet machine (12-09: load 15-43 all day). Run by a nightly shell schedule,
# detached (`nohup ... &`): three runs take longer than the scheduler's fixed 600 s shell limit (12-10).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
MX="${MIXPEEK_REPO:-$HOME/Dev/mixpeek}"
LOG="$(mktemp -t overnight-scoreboard)"
cd "$REPO" || exit 1
# The scheduler's python3 can be one without minipeek's dependencies (12-10: /Library/Frameworks 3.12 had no fastapi,
# onnxruntime or msgpack, and every reading was an import error). Use the first python3 that has them, or stop.
PY=""
for c in "${MINIPEEK_PYTHON:-}" /usr/local/opt/python@3.11/bin/python3.11 python3.11 python3; do
  [ -n "$c" ] || continue
  if "$c" -c "import fastapi, onnxruntime, msgpack, minipeek" >/dev/null 2>&1; then PY="$c"; break; fi
done
fail() {  # the run is detached from the scheduler (its shell limit is 600 s), so it reports its own failure
  echo "FAILED: $1" >> "$LOG"
  # MINIPEEK_NOTIFY_CMD: an optional command that reads a failure message on stdin
  [ -n "${MINIPEEK_NOTIFY_CMD:-}" ] && bash -c "$MINIPEEK_NOTIFY_CMD" <<MSG >/dev/null 2>&1
Overnight scoreboard failed: $1. Log: $LOG
MSG
  exit 1
}
[ -n "$PY" ] || fail "no python3 here imports fastapi, onnxruntime, msgpack and minipeek"
echo "python: $PY" >> "$LOG"
sync_main() {  # this checkout on top of origin/main, its own commits kept; a conflict leaves it as it was
  env -u GH_TOKEN git fetch -q origin main >> "$LOG" 2>&1 || return 1
  git rebase -q origin/main >> "$LOG" 2>&1 || { git rebase --abort >> "$LOG" 2>&1; return 1; }
}
# Measure today's main. Without this, one lost push left the checkout behind and four nights read the same old code.
sync_main || fail "the checkout could not be brought up to origin/main"
echo "load before: $(uptime)" >> "$LOG"
for n in 1 2 3; do
  nice -n 10 "$PY" scripts/scoreboard.py --mixpeek "$MX" \
    --note "overnight $(date +%m-%d) $n/3, load $(uptime | sed 's/.*averages: //')" >> "$LOG" 2>&1 \
    || fail "scoreboard run $n/3 exited non-zero"
done
"$PY" scripts/parity_goal.py > docs/goal-verdict.json 2>>"$LOG"  # exit 1 means "not all axes settled", a verdict
"$PY" -c "import json;json.load(open('docs/goal-verdict.json'))['summary']" 2>>"$LOG" || fail "the goal checker wrote no verdict"
git add docs/scoreboard.json docs/goal-verdict.json
git commit -q -m "scoreboard: overnight runs $(date +%m-%d), goal checker $("$PY" -c "import json;print(json.load(open('docs/goal-verdict.json'))['summary'])" 2>/dev/null)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- docs/scoreboard.json docs/goal-verdict.json || fail "the scoreboard commit failed"
pushed=""
for n in 1 2 3; do  # main can move during the runs: rebase and push again
  sync_main && env -u GH_TOKEN git push -q origin HEAD:main >> "$LOG" 2>&1 && { pushed=1; break; }
done
[ -n "$pushed" ] || fail "the scoreboard commit is local only: the push to main failed"
echo "done $(date); log $LOG" >> "$LOG"
