"""Give a coding agent a goal and sample files, with minipeek's MCP server, and measure how directly it gets there.

    python scripts/agent_trial.py "PROMPT" --home DIR [--agent claude|gemini|codex|grok] [--model M] [--out trial.json]

Any agent that speaks MCP can drive minipeek; this runs one of four headless:

- claude: `claude -p`, minipeek's tools only (--strict-mcp-config, --allowedTools mcp__minipeek__*)
- gemini: `gemini -p` with a project .gemini/settings.json naming minipeek (trusted), shell and edits left unapproved
- codex:  `codex exec --json` with minipeek under mcp_servers, a read-only sandbox, no approvals
- grok:   `grok -p` (Grok Build) with minipeek in .grok/config.toml; shell, edits and web refused

It reports the calls in order, whether `explore` was the first call to minipeek and whether it succeeded, turns,
wall time, tokens or cost, and the answer. One shot means the agent's first call is `explore`, explore builds a winner,
and no other minipeek call follows. A client's own housekeeping (Claude Code's ToolSearch, Gemini's update_topic) is
not a call to minipeek and does not count.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HOUSEKEEPING = {"ToolSearch", "update_topic"}
# Vertex list prices per million tokens (in, out), for a cost estimate of Gemini runs
GEMINI_USD = {"gemini-2.5-pro": (1.25, 10.0), "gemini-2.5-flash": (0.30, 2.50), "gemini-3.1-pro": (2.0, 12.0),
             "gemini-3-pro": (2.0, 12.0)}


def server_cmd(python: str, home: str) -> list[str]:
    cmd = [python, "-m", "minipeek.cli", "--home", home, "mcp"]
    # a universal Python started by an x86 client (node under Rosetta) runs as x86 and cannot load arm64 wheels
    if sys.platform == "darwin" and platform.machine() == "arm64" and shutil.which("arch"):
        cmd = ["arch", "-arm64", *cmd]
    return cmd


def run_claude(a, work: Path, cmd: list[str], env: dict) -> dict:
    (work / "mcp.json").write_text(json.dumps({"mcpServers": {"minipeek": {"command": cmd[0], "args": cmd[1:], "env": env}}}))
    p = subprocess.run(["claude", "-p", a.prompt, "--mcp-config", str(work / "mcp.json"), "--strict-mcp-config",
                        "--allowedTools", "mcp__minipeek__*", "--model", a.model or "sonnet", "--setting-sources", "project",
                        "--max-budget-usd", str(a.max_usd), "--output-format", "stream-json", "--verbose"],
                       cwd=work, capture_output=True, text=True, timeout=a.timeout)
    calls, turns, final, cost, ids = [], 0, "", None, {}
    for line in p.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("type") == "assistant":
            turns += 1
            for c in m["message"].get("content", []):
                if c.get("type") == "tool_use":
                    ids[c["id"]] = len(calls)
                    calls.append({"tool": c["name"].replace("mcp__minipeek__", ""), "args": json.dumps(c.get("input"))[:300]})
        elif m.get("type") == "user":
            for c in (m.get("message") or {}).get("content", []) or []:
                if isinstance(c, dict) and c.get("type") == "tool_result" and c.get("tool_use_id") in ids:
                    calls[ids[c["tool_use_id"]]]["ok"] = not c.get("is_error")
        elif m.get("type") == "result":
            final, cost = m.get("result") or "", m.get("total_cost_usd")
    return {"calls": calls, "turns": turns, "final": final, "cost_usd": cost, "rc": p.returncode, "stderr": p.stderr}


def run_gemini(a, work: Path, cmd: list[str], env: dict) -> dict:
    (work / ".gemini").mkdir(exist_ok=True)
    (work / ".gemini" / "settings.json").write_text(json.dumps({
        "security": {"auth": {"selectedType": "vertex-ai"}},
        "mcpServers": {"minipeek": {"command": cmd[0], "args": cmd[1:], "env": env, "trust": True, "timeout": a.timeout * 1000}}}))
    genv = {**os.environ, "GEMINI_CLI_TRUST_WORKSPACE": "true", "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GOOGLE_CLOUD_PROJECT": a.gcp_project, "GOOGLE_CLOUD_LOCATION": a.gcp_location}
    genv.pop("GOOGLE_API_KEY", None)
    genv.pop("GEMINI_API_KEY", None)
    model = a.model or "gemini-3.1-pro-preview"
    p = subprocess.run(["gemini", "-m", model, "-p", a.prompt, "--output-format", "stream-json",
                        "--allowed-mcp-server-names", "minipeek"], cwd=work, env=genv, capture_output=True, text=True,
                       timeout=a.timeout)
    calls, turns, final, ids, tin, tout = [], 0, [], {}, 0, 0
    for line in p.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        t = m.get("type")
        if t == "tool_use":
            name = m.get("tool_name", "")
            for pre in ("mcp_minipeek_", "minipeek__"):
                name = name.removeprefix(pre)
            ids[m.get("tool_id")] = len(calls)
            calls.append({"tool": name, "args": json.dumps(m.get("parameters"))[:300]})
        elif t == "tool_result" and m.get("tool_id") in ids:
            calls[ids[m["tool_id"]]]["ok"] = m.get("status") == "success"
        elif t == "message" and m.get("role") == "assistant":
            final.append(m.get("content") or "")
            if not m.get("delta"):
                turns += 1
        elif t == "result":
            st = m.get("stats") or {}
            tin, tout = st.get("input_tokens") or 0, st.get("output_tokens") or 0
    price = next((v for k, v in GEMINI_USD.items() if model.startswith(k)), None)
    cost = round(tin / 1e6 * price[0] + tout / 1e6 * price[1], 4) if price else None
    return {"calls": calls, "turns": turns, "final": "".join(final), "cost_usd": cost, "tokens": [tin, tout],
            "rc": p.returncode, "stderr": p.stderr}


def run_codex(a, work: Path, cmd: list[str], env: dict) -> dict:
    codex = a.codex or shutil.which("codex") or "codex"
    toml = lambda v: json.dumps(v)  # noqa: E731  (a JSON string or list is valid TOML here)
    # --approve-for-me: "never" rejects every MCP call; automatic review approves minipeek's and keeps the sandbox
    args = [codex, "exec", "--json", "--skip-git-repo-check", "--approve-for-me", "-C", str(work),
            "-c", f"mcp_servers.minipeek.command={toml(cmd[0])}", "-c", f"mcp_servers.minipeek.args={toml(cmd[1:])}",
            "-c", "mcp_servers.minipeek.env={" + ", ".join(f"{k} = {toml(v)}" for k, v in env.items()) + "}",
            "-c", 'mcp_servers.minipeek.env_vars=["OPENAI_API_KEY", "MIXPEEK_API_KEY", "GEMINI_API_KEY"]',
            "-c", f"mcp_servers.minipeek.tool_timeout_sec={a.timeout}", "-c", "mcp_servers.minipeek.startup_timeout_sec=120"]
    args += ["-m", a.model or "gpt-6-luna"]  # a model a ChatGPT sign-in can use
    p = subprocess.run([*args, a.prompt], cwd=work, capture_output=True, text=True, timeout=a.timeout)
    calls, turns, final, usage = [], 0, "", {}
    for line in p.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        it = m.get("item") or {}
        if m.get("type") == "item.completed":
            if it.get("type") == "mcp_tool_call":
                calls.append({"tool": it.get("tool"), "args": json.dumps(it.get("arguments"))[:300],
                              "ok": it.get("status") == "completed" and not it.get("error")})
            elif it.get("type") == "command_execution":
                calls.append({"tool": "shell", "args": str(it.get("command"))[:300], "ok": it.get("exit_code") == 0})
            elif it.get("type") == "agent_message":
                final = it.get("text") or final
                turns += 1
        elif m.get("type") == "turn.completed":
            usage = m.get("usage") or usage
    return {"calls": calls, "turns": turns, "final": final, "cost_usd": None,
            "tokens": [usage.get("input_tokens"), usage.get("output_tokens")], "rc": p.returncode, "stderr": p.stderr}


def run_grok(a, work: Path, cmd: list[str], env: dict) -> dict:
    """Grok Build (xAI's `grok`): minipeek in the project's .grok/config.toml, headless with streaming JSON.
    Needs `grok login` or XAI_API_KEY. Shell, edits and the web are refused, so minipeek's tools are what it has."""
    q = lambda v: json.dumps(v)  # noqa: E731  (a JSON string or list is valid TOML here)
    (work / ".grok").mkdir(exist_ok=True)
    (work / ".grok" / "config.toml").write_text(
        "[mcp_servers.minipeek]\n" f"command = {q(cmd[0])}\n" f"args = {q(cmd[1:])}\n"
        "env = {" + ", ".join(f"{k} = {q(v)}" for k, v in env.items()) + "}\n"
        f"startup_timeout_sec = 120\ntool_timeout_sec = {a.timeout}\n")
    args = [a.grok or shutil.which("grok") or os.path.expanduser("~/.local/bin/grok"), "-p", a.prompt,
            "--output-format", "streaming-json", "--no-auto-update", "--always-approve", "--max-turns", "30",
            "--disallowed-tools", "run_terminal_cmd,search_replace,write,edit_file,delete_file,web_search,web_fetch,Agent"]
    if a.model:
        args += ["-m", a.model]
    p = subprocess.run(args, cwd=work, capture_output=True, text=True, timeout=a.timeout)
    calls, ids, final, turns, usage, cost = [], {}, [], 0, {}, None
    for line in p.stdout.splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        t = m.get("type")
        if t == "tool_call":
            name = (m.get("toolName") or "").removeprefix("minipeek__")
            ids[m.get("toolCallId")] = len(calls)
            calls.append({"tool": name, "args": json.dumps(m.get("rawInput"))[:300]})
        elif t == "tool_call_update" and m.get("toolCallId") in ids and m.get("status") in ("completed", "failed"):
            calls[ids[m["toolCallId"]]]["ok"] = m["status"] == "completed"
        elif t == "text":
            final.append(m.get("data") or "")
        elif t == "end":
            turns, usage, cost = m.get("num_turns") or 0, m.get("usage") or {}, m.get("total_cost_usd")
    return {"calls": calls, "turns": turns, "final": "".join(final), "cost_usd": cost,
            "tokens": [usage.get("input_tokens"), usage.get("output_tokens")], "rc": p.returncode, "stderr": p.stderr}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--home", required=True)
    ap.add_argument("--agent", default="claude", choices=("claude", "gemini", "codex", "grok"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--python", default=sys.executable, help="the Python that runs minipeek's MCP server")
    ap.add_argument("--out")
    ap.add_argument("--max-usd", type=float, default=1.0)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--codex", default=None, help="the codex binary")
    ap.add_argument("--grok", default=None, help="the grok binary (Grok Build)")
    ap.add_argument("--gcp-project", default=os.environ.get("GOOGLE_CLOUD_PROJECT", ""))
    ap.add_argument("--gcp-location", default=os.environ.get("GOOGLE_CLOUD_LOCATION", "global"))
    a = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    work = Path(tempfile.mkdtemp(prefix=f"minipeek-trial-{a.agent}-"))
    env = {"PYTHONPATH": str(repo)} if a.agent != "gemini" else {}  # gemini refuses PYTHONPATH; use an installed minipeek
    # minipeek's own settings (and a model key for its judge) reach the server whatever the client passes through
    # (settings only: keys are never written into a client's config or arguments; clients pass them on by name)
    env.update({k2: v for k2, v in os.environ.items() if k2.startswith("MINIPEEK_") or k2 == "OMP_NUM_THREADS"})
    cmd = server_cmd(a.python, a.home)
    t0 = time.time()
    try:
        r = {"claude": run_claude, "gemini": run_gemini, "codex": run_codex, "grok": run_grok}[a.agent](a, work, cmd, env)
    except subprocess.TimeoutExpired:
        r = {"calls": [], "turns": 0, "final": "", "cost_usd": None, "rc": None, "stderr": f"timed out after {a.timeout} s"}
    mine = [c for c in r["calls"] if c["tool"] not in HOUSEKEEPING]
    first = mine[:1]
    explore_ok = bool(first) and first[0]["tool"] == "explore" and first[0].get("ok") is not False
    minipeek_calls = [c for c in mine if c["tool"] not in ("shell", "run_shell_command", "read_file", "list_directory", "glob",
                                                           "Bash", "Read")]
    rec = {"agent": a.agent, "model": a.model, "prompt": a.prompt, "seconds": round(time.time() - t0, 1), "turns": r["turns"],
           "tool_calls": len(mine), "calls": r["calls"], "explore_first": bool(first) and first[0]["tool"] == "explore",
           "explore_ok": explore_ok,
           "one_shot": explore_ok and [c["tool"] for c in minipeek_calls] == ["explore"] and len(mine) == 1,
           "answer_has_ui_link": "#/explore/" in r["final"], "cost_usd": r.get("cost_usd"), "tokens": r.get("tokens"),
           "final": r["final"][:3000], "stderr": (r.get("stderr") or "")[-1500:] if r.get("rc") else ""}
    print(json.dumps({k: v for k, v in rec.items() if k not in ("final", "stderr", "prompt")}, indent=1))
    print("---\n" + rec["final"][:2500])
    if a.out:
        Path(a.out).write_text(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
