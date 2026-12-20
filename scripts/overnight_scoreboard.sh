#!/bin/bash
# Three scoreboard runs (best of 3 each) in the quiet hours, then the goal checker's verdict, committed.
# The timing axes can only settle on a quiet machine (12-09: load 15-43 all day). Run by a nightly shell schedule,
# detached (`nohup ... &`): three runs take longer than the scheduler's fixed 600 s shell limit (12-10).
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
MX="${MIXPEEK_REPO:-$HOME/Dev/mixpeek}"
LOG="$(mktemp -t overnight-scoreboard)"
# Measure in a worktree of its own at origin/main, never in the checkout people edit: an uncommitted edit there stopped
# the rebase (12-20), and before that a measured checkout could hold work nobody had pushed.
WT="${MINIPEEK_SCOREBOARD_WORKTREE:-$HOME/.minipeek/scoreboard-worktree}"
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
env -u GH_TOKEN git -C "$REPO" fetch -q origin main >> "$LOG" 2>&1 || fail "could not fetch origin/main"
if [ ! -e "$WT/.git" ]; then
  mkdir -p "$(dirname "$WT")"
  git -C "$REPO" worktree prune >> "$LOG" 2>&1
  git -C "$REPO" worktree add -q --detach "$WT" origin/main >> "$LOG" 2>&1 || fail "could not make the worktree $WT"
fi
cd "$WT" || fail "no worktree at $WT"
# Today's main exactly. This worktree is the scoreboard's alone, so whatever an earlier night left in it goes.
git checkout -q --detach origin/main >> "$LOG" 2>&1 && git reset -q --hard origin/main >> "$LOG" 2>&1 \
  || fail "the worktree could not be put on origin/main"
export PYTHONPATH="$WT${PYTHONPATH:+:$PYTHONPATH}"  # this tree's minipeek, never an editable install's checkout
sync_main() {  # the scoreboard commit on top of origin/main; a conflict leaves it as it was
  env -u GH_TOKEN git fetch -q origin main >> "$LOG" 2>&1 || return 1
  git rebase -q origin/main >> "$LOG" 2>&1 || { git rebase --abort >> "$LOG" 2>&1; return 1; }
}
echo "measuring $(git rev-parse --short HEAD) in $WT" >> "$LOG"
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
