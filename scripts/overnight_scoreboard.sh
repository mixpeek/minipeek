#!/bin/bash
# Three scoreboard runs (best of 3 each) in the quiet hours, then the goal checker's verdict, committed.
# The timing axes can only settle on a quiet machine (12-09: load 15-43 all day). Run by an amux shell schedule.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
MX="${MIXPEEK_REPO:-$HOME/Dev/mixpeek}"
LOG="$(mktemp -t overnight-scoreboard)"
cd "$REPO" || exit 1
echo "load before: $(uptime)" >> "$LOG"
for n in 1 2 3; do
  AMUX_RESOURCES_ACK="overnight scoreboard" nice -n 10 python3 scripts/scoreboard.py --mixpeek "$MX" \
    --note "overnight $(date +%m-%d) $n/3, load $(uptime | sed 's/.*averages: //')" >> "$LOG" 2>&1
done
python3 scripts/parity_goal.py > docs/goal-verdict.json 2>>"$LOG"
git add docs/scoreboard.json docs/goal-verdict.json
git commit -q -m "scoreboard: overnight runs $(date +%m-%d), goal checker $(python3 -c "import json;print(json.load(open('docs/goal-verdict.json'))['summary'])" 2>/dev/null)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- docs/scoreboard.json docs/goal-verdict.json && env -u GH_TOKEN git push -q origin HEAD:main >> "$LOG" 2>&1
echo "done $(date); log $LOG" >> "$LOG"
