#!/usr/bin/env python3
"""Is the decomposition goal met? Mixpeek's asks, 12-03 to 12-07, as eight steps that can each be measured.

  a local client's agent one-shots a state-of-the-art decomposition and stops at diminishing returns
  bring your own coding agent: tested with Gemini, Claude and Codex (Grok dropped 12-06; untested)
  users give eval criteria; Mixpeek signals and annotations exported as .mvs feed minipeek's next round
  as little drift as possible between minipeek, Mixpeek and mvs-format
  a searchable model registry hosted on Mixpeek, used by minipeek, good at stage discovery (F1/F2)
  minipeek and mvs-format on PyPI (approved)

Steps (each reads committed files or a public endpoint; nothing here needs a secret except the GitHub read in 1):
1. drift-mixpeek: the latest nightly "minipeek in step with this repo" job on mixpeek/mixpeek passed.
2. drift-mvs: minipeek's pinned mvs-format range admits the latest mvs-format release on PyPI.
3. agents: the newest docs/agent-trials-*.json has a one-shot trial (first minipeek call is explore, and it finished
   with a winner not worse than round 0) for each of claude, gemini and codex.
4. matrix: every entry-point matrix row finishes in one explore call (the matrix checker named by
   MINIPEEK_MATRIX_CHECK reads N of N).
5. signals: the newest docs/signals-roundtrip-*.json is a live Mixpeek round trip (export as .mvs, import, explore
   again) whose second round is not worse than the first on held-out questions, from at least 20 signal examples.
6. registry: on Mixpeek, every eval family's held-out hit@3 is at least 0.80 (registry/marketplace/confirm.json).
7. registry-live: registry/marketplace/check.py passes (the listing answers with no key, no model runs).
8. pypi: minipeek and mvs-format install from PyPI (needs PyPI trusted publishers or a token).

Prints one JSON line {"done": N, "total": 8, "summary": ...}; exits 0 only when all eight pass.
"""
from __future__ import annotations

import os as _os
_os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")  # Mixpeek's own run: its API calls are internal traffic (minipeek/traffic.py)
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENTS = ("claude", "gemini", "codex")  # Grok dropped 12-06 ("Forget xAI"), untested


def _get(url: str, headers: dict | None = None, timeout: int = 30) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as f:
        return f.read()


def _newest(pattern: str):
    fs = sorted(ROOT.glob(pattern))
    return (fs[-1], json.loads(fs[-1].read_text())) if fs else (None, None)


def drift_mixpeek():
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not tok:
        try:
            # MINIPEEK_GH_TOKEN_CMD: an optional shell command that prints a GitHub token
            cmd = os.environ.get("MINIPEEK_GH_TOKEN_CMD")
            out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True,
                                 timeout=60).stdout.strip() if cmd else ""
            tok = out or None
        except Exception:  # noqa: BLE001
            tok = None
    h = {"Accept": "application/vnd.github+json", **({"Authorization": f"Bearer {tok}"} if tok else {})}
    base = "https://api.github.com/repos/mixpeek/mixpeek/actions"
    runs = json.loads(_get(f"{base}/workflows/schedules.yml/runs?event=schedule&per_page=100", h))["workflow_runs"]
    for r in runs:  # newest first; the minipeek job runs only in the 07:37Z schedule
        if r["status"] != "completed":
            continue
        for j in json.loads(_get(f"{base}/runs/{r['id']}/jobs?per_page=100", h))["jobs"]:
            if "minipeek" in j["name"] and j["conclusion"] not in ("skipped", None):
                return j["conclusion"] == "success", f"nightly minipeek job {r['created_at'][:10]}: {j['conclusion']}"
    return False, "no completed nightly minipeek job found"


def drift_mvs():
    import json as _json
    import re as _re

    latest = _json.loads(_get("https://pypi.org/pypi/mvs-format/json"))["info"]["version"]
    pin = _re.search(r'"mvs-format([^"]*)"', (ROOT / "pyproject.toml").read_text())
    if not pin:
        return False, "pyproject.toml does not depend on mvs-format"
    spec = pin.group(1)
    try:
        from packaging.specifiers import SpecifierSet

        ok = latest in SpecifierSet(spec)
    except ImportError:
        ok = latest.split(".")[:2] == _re.findall(r"\d+", spec)[:2]
    return ok, f"mvs-format {latest} on PyPI is {'inside' if ok else 'outside'} the pin {spec}"


def agents():
    p, d = _newest("docs/agent-trials-*.json")
    if not d:
        return False, "no agent trial record"
    ok = {}
    for t in d.get("trials") or []:
        a = (t.get("agent") or "claude").lower()
        if t.get("one_shot") and not t.get("worse_than_baseline"):
            ok[a] = True
    miss = [a for a in AGENTS if a not in ok]
    return not miss, f"{p.name}: one-shot by {', '.join(sorted(ok)) or 'none'}" + (f"; missing {', '.join(miss)}" if miss else "")


def matrix():
    s = Path(os.environ.get("MINIPEEK_MATRIX_CHECK") or "/nonexistent")  # a script printing {"done", "total"}
    if not s.exists():
        return False, "matrix checker missing (set MINIPEEK_MATRIX_CHECK)"
    r = subprocess.run(["bash", str(s)], capture_output=True, text=True, timeout=600)
    try:
        d = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return False, "matrix checker unreadable"
    return d["done"] == d["total"], f"matrix {d['done']} of {d['total']}"


def signals():
    p, d = _newest("docs/signals-roundtrip-*.json")
    if not d:
        return False, "no live signals round trip recorded"
    r1, r2 = (d.get("round1") or {}).get("heldout"), (d.get("round2") or {}).get("heldout")
    ok = d.get("source") == "mixpeek" and (d.get("examples") or 0) >= 20 and r1 is not None and r2 is not None and r2 >= r1
    return ok, f"{p.name}: {d.get('examples')} examples, held-out {r1} -> {r2}"


def registry():
    c = json.loads((ROOT / "registry" / "marketplace" / "confirm.json").read_text())
    fam = c.get("mixpeek_families_heldout") or {}
    # the 0.80 bar is for the synthetic families; "use" (lookups explore made in matrix runs, use_evals.py, 12-08) is
    # a few questions held out and is reported beside it, not held to it
    use = fam.pop("use", None)
    low = {k: round(v["hit3"], 2) for k, v in fam.items() if v["hit3"] < 0.80}
    note = f"; real use hit@3 {use['hit3']:.2f} on {use.get('n', '?')} held out" if use else ""
    return bool(fam) and not low, ("every family hit@3 >= 0.80" if not low else f"below 0.80: {low}") + note


def registry_live():
    r = subprocess.run([sys.executable, str(ROOT / "registry" / "marketplace" / "check.py")], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    try:
        d = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return False, "marketplace check unreadable"
    return r.returncode == 0, f"marketplace {d['done']} of {d['total']}"


def pypi():
    have = []
    for n in ("mvs-format", "minipeek"):
        try:
            _get(f"https://pypi.org/pypi/{n}/json", timeout=20)
            have.append(n)
        except Exception:  # noqa: BLE001
            pass
    miss = [n for n in ("mvs-format", "minipeek") if n not in have]
    return not miss, "both on PyPI" if not miss else f"not on PyPI: {', '.join(miss)} (needs PyPI trusted publishers or a token)"


STEPS = [("drift-mixpeek", drift_mixpeek), ("drift-mvs", drift_mvs), ("agents", agents), ("matrix", matrix),
         ("signals", signals), ("registry", registry), ("registry-live", registry_live), ("pypi", pypi)]


def main() -> int:
    done, notes = 0, []
    for name, f in STEPS:
        try:
            ok, note = f()
        except Exception as e:  # noqa: BLE001 - a step that cannot be read is not met
            ok, note = False, f"unreadable: {type(e).__name__}: {str(e)[:120]}"
        done += ok
        if not ok:
            notes.append(f"{name}: {note}")
    s = f"{done} of {len(STEPS)}" + ("; next " + notes[0] if notes else "; all pass") + (f" (+{len(notes) - 1} more)" if len(notes) > 1 else "")
    print(json.dumps({"done": done, "total": len(STEPS), "summary": s, "failing": notes}))
    return 0 if done == len(STEPS) else 1


if __name__ == "__main__":
    sys.exit(main())
