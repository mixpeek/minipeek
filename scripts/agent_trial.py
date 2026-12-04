"""Give an agent a goal and sample files, with only minipeek's MCP tools, and measure how directly it gets there.

    python scripts/agent_trial.py "PROMPT" --home DIR [--model sonnet] [--out trial.json]

Runs `claude -p` with minipeek's MCP server (this checkout, MINIPEEK_HOME=DIR) and no other tools, then reports:
the tool calls in order, how many turns and tool calls it took, whether `explore` was its first call, whether the
answer names the winning decomposition and the UI link, wall time and cost. One shot means one tool call, `explore`,
and an answer that carries its result.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--home", required=True)
    ap.add_argument("--model", default="sonnet")
    ap.add_argument("--python", default=sys.executable, help="the Python that runs minipeek's MCP server")
    ap.add_argument("--out")
    ap.add_argument("--max-usd", type=float, default=1.0)
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    work = Path(tempfile.mkdtemp(prefix="minipeek-trial-"))
    cfg = {"mcpServers": {"minipeek": {"command": a.python, "args": ["-m", "minipeek.cli", "--home", a.home, "mcp"],
                                       "env": {"PYTHONPATH": str(repo)}}}}
    (work / "mcp.json").write_text(json.dumps(cfg))
    t0 = time.time()
    p = subprocess.run(["claude", "-p", a.prompt, "--mcp-config", str(work / "mcp.json"), "--strict-mcp-config",
                        "--allowedTools", "mcp__minipeek__*", "--model", a.model, "--setting-sources", "project",
                        "--max-budget-usd", str(a.max_usd), "--output-format", "stream-json", "--verbose"],
                       cwd=work, capture_output=True, text=True, timeout=1800)
    calls, turns, final, cost, usage = [], 0, "", None, {}
    for line in p.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("type") == "assistant":
            turns += 1
            for c in m["message"].get("content", []):
                if c.get("type") == "tool_use":
                    calls.append({"tool": c["name"].replace("mcp__minipeek__", ""), "args": json.dumps(c.get("input"))[:300]})
        elif m.get("type") == "result":
            final, cost, usage = m.get("result") or "", m.get("total_cost_usd"), m.get("usage") or {}
    rec = {"prompt": a.prompt, "model": a.model, "seconds": round(time.time() - t0, 1), "turns": turns,
           "tool_calls": len(calls), "calls": calls, "explore_first": [c["tool"] for c in calls if c["tool"] != "ToolSearch"][:1] == ["explore"],
           # Claude Code loads MCP tools on demand (ToolSearch): that is the client's step, not a call to minipeek
           "one_shot": [c["tool"] for c in calls if c["tool"] != "ToolSearch"] == ["explore"],
           "answer_has_winner": "winner" in final.lower() or "best decomposition" in final.lower(),
           "answer_has_ui_link": "#/explore/" in final, "cost_usd": cost, "final": final[:3000],
           "stderr": p.stderr[-1500:] if p.returncode else ""}
    print(json.dumps({k: v for k, v in rec.items() if k not in ("final", "stderr")}, indent=1))
    print("---\n" + final[:2500])
    if a.out:
        Path(a.out).write_text(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
