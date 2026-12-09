#!/usr/bin/env python3
"""How close minipeek is to Mixpeek's product surface (docs/PARITY.md). One JSON line; exit 0 only at full parity.

    python scripts/parity_check.py [--mixpeek ~/Dev/mixpeek] [--e2e] [--gaps]

routes: every operation in Mixpeek's server/openapi.json under an in-scope tag, and how many minipeek serves (same
method and path, parameters by position). --e2e also runs Mixpeek's product e2e scripts (E2E below) against a fresh
minipeek server and counts the ones that pass. --gaps lists the missing routes by tag.
"""
from __future__ import annotations

import os as _os
_os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")  # Mixpeek's own run: its API calls are internal traffic (minipeek/traffic.py)
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_OF_SCOPE = {
    "Account", "Authentication", "Signup", "Onboarding", "Quickstart", "Pricing", "Support", "Notifications",
    "Public Notifications API", "Data Subject Access Requests", "Namespace Migrations", "Extractor Publishing",
    "Public Extractor Marketplace", "Apps", "Public Apps API", "Scaffold Templates", "Retriever API Keys",
}
# Mixpeek's product e2e scripts (server/scripts/e2e/), each run as: python <script> --base-url URL --api-key KEY
E2E = ["dev_e2e_test.py", "edge_lineage_e2e.py", "object_edges_traverse_e2e.py", "counts_truth_e2e.py"]


def norm(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "{}", path.rstrip("/"))


def in_scope(tag: str) -> bool:
    return tag not in OUT_OF_SCOPE and not tag.startswith("Organization")


def mixpeek_routes(repo: Path) -> dict[tuple[str, str], str]:
    spec = json.loads((repo / "server" / "openapi.json").read_text())
    out = {}
    for p, ops in spec["paths"].items():
        for m, op in ops.items():
            if m in ("get", "post", "put", "patch", "delete"):
                out[(m.upper(), norm(p))] = (op.get("tags") or ["?"])[0]
    return out


def minipeek_routes() -> set[tuple[str, str]]:
    sys.path.insert(0, str(ROOT))
    from minipeek.server import create_app

    out = set()
    for r in create_app().routes:
        for m in getattr(r, "methods", None) or []:
            if getattr(r, "path", "").startswith("/v1"):
                out.add((m.upper(), norm(r.path)))
    return out


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


PARITY_NEEDS = {"onnxruntime": "models", "tokenizers": "models", "huggingface_hub": "models", "jinja2": "templates",
                "httpx": "parity", "psutil": "parity", "requests": "parity"}


def preflight(py: str) -> list[str]:
    """Packages the e2e run needs that `py` cannot import. Without them every batch fails inside minipeek and the
    scripts see a bare 500 (Mixpeek's staging job, 12-09: minipeek installed without its models extra)."""
    code = ("import importlib.util,json;print(json.dumps([m for m in %r if importlib.util.find_spec(m) is None]))"
            % list(PARITY_NEEDS))
    out = subprocess.run([py, "-c", code], capture_output=True, text=True)
    try:
        return json.loads(out.stdout.strip() or "[]")
    except ValueError:
        return list(PARITY_NEEDS)


WARM = ("multilingual_e5_large_instruct_v1", "all_minilm_l6_v2_v1")  # the text models Mixpeek's e2e scripts use


def warm(env: dict) -> dict:
    """Download and load the e2e scripts' models before any script runs, outside their timers. On a cold cache the
    first batch otherwise spends its whole timeout downloading E5 (Mixpeek's staging job and a cold local run, 12-09:
    dev_e2e timed out at 120 s and edge_lineage's connection reset mid-download). -> {model: seconds or error}."""
    code = ("import json,sys,time\nfrom minipeek import embed\nout={}\nfor m in sys.argv[1:]:\n    t=time.time()\n"
            "    try:\n        embed.embedder(m).text(['warm'], role='query'); out[m]=round(time.time()-t,1)\n"
            "    except Exception as e:\n        out[m]=f'{type(e).__name__}: {e}'[:200]\nprint(json.dumps(out))")
    p = subprocess.run([sys.executable, "-c", code, *WARM], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=3600)
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": p.stderr[-400:]}


def run_e2e(repo: Path) -> dict:
    home = tempfile.mkdtemp(prefix="parity-")
    port = free_port()
    env = {**os.environ, "MINIPEEK_HOME": home, "MINIPEEK_REGISTRY": "off", "MINIPEEK_EMBEDDINGS": "onnx",
           "MINIPEEK_LOG_LEVEL": os.environ.get("MINIPEEK_LOG_LEVEL", "info")}  # the access log: which request failed
    warmed = warm(env)
    print(f"models warmed before the e2e scripts (seconds): {json.dumps(warmed)}", file=sys.stderr)
    log_path = Path(home) / "server.log"  # kept: a script's 500 is explained only by the server's traceback
    log_fh = open(log_path, "w")
    srv = subprocess.Popen([sys.executable, "-m", "minipeek.cli", "serve", "--port", str(port)], cwd=ROOT, env=env,
                           stdout=log_fh, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(url + "/v1/health", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        res = {}
        py = repo / "server" / ".venv" / "bin" / "python"
        # the server runs on this interpreter (models, templates); the drivers run on Mixpeek's venv when there is one,
        # else on this one too (httpx, psutil, requests)
        drivers = str(py) if py.exists() else sys.executable
        server_side = [m for m in preflight(sys.executable) if PARITY_NEEDS[m] != "parity"]
        driver_side = [m for m in preflight(drivers) if PARITY_NEEDS[m] == "parity"]
        missing = sorted(set(server_side + driver_side))
        if missing:
            msg = (f"missing {', '.join(missing)}: install minipeek with its parity extra "
                   f"(pip install -e '.[parity]') before --e2e")
            return {s: {"pass": False, "seconds": 0, "steps_passed": 0, "failed_at": msg, "tail": [msg], "server_tail": []}
                    for s in E2E}
        for s in E2E:
            t = time.time()
            src = (repo / "server" / "scripts" / "e2e" / s).read_text()
            extra = []
            if s == "dev_e2e_test.py":
                # 360 s: CI embeds the 100 objects with E5-large on one thread at nice 19 beside the merge queue,
                # and 120 s ran out mid-batch with the server answering every poll (run 48263310079, 12-09)
                extra = ["--no-cleanup", "--batch-timeout", os.environ.get("PARITY_BATCH_TIMEOUT_S", "360"),
                         "--cluster-timeout", "60"]
            elif '"--namespace"' in src:
                # each script's own namespace, created first (Mixpeek's e2e assume it exists on the target)
                nsn = ("e2e-" + s[:-3]).replace("_", "-")
                for n in (nsn, "edges-e2e"):
                    req = urllib.request.Request(url + "/v1/namespaces", data=json.dumps({"namespace_name": n}).encode(),
                                                 headers={"Content-Type": "application/json"}, method="POST")
                    try:
                        urllib.request.urlopen(req, timeout=10)
                    except Exception:
                        pass
                extra = ["--namespace", nsn]
            p = subprocess.run([str(py if py.exists() else sys.executable), f"scripts/e2e/{s}", "--base-url", url,
                                "--api-key", "minipeek-local", *extra], cwd=repo / "server",
                               capture_output=True,
                               text=True, timeout=1800)
            log = p.stdout + p.stderr
            steps = [ln[3:].strip() for ln in log.splitlines() if ln.startswith("-- ")]
            failed_at = (steps[-1] if steps else (log.strip().splitlines() or ["?"])[-1][:200]) if p.returncode else None
            server_tail, alive = [], srv.poll() is None
            if p.returncode:
                log_fh.flush()
                lines = log_path.read_text(errors="replace").splitlines()
                tb = [i for i, ln in enumerate(lines) if ln.startswith(("Traceback", "unhandled error"))]
                server_tail = lines[tb[-1]:][-30:] if tb else lines[-25:]
            res[s] = {"pass": p.returncode == 0, "seconds": round(time.time() - t, 1), "server_tail": server_tail,
                      "server_alive": alive, **({} if alive else {"server_exit": srv.returncode}),
                      "steps_passed": len(steps) - (1 if failed_at else 0), "failed_at": failed_at,
                      "tail": (p.stdout + p.stderr).strip().splitlines()[-40:]}
        return res
    finally:
        srv.terminate()
        log_fh.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixpeek", default=os.environ.get("MIXPEEK_REPO", str(Path.home() / "Dev" / "mixpeek")))
    ap.add_argument("--e2e", action="store_true")
    ap.add_argument("--gaps", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    repo = Path(a.mixpeek)
    mx = mixpeek_routes(repo)
    mine = minipeek_routes()
    scope = {k: t for k, t in mx.items() if in_scope(t)}
    have = {k for k in scope if k in mine}
    by = defaultdict(lambda: [0, 0])
    for k, t in scope.items():
        by[t][1] += 1
        by[t][0] += k in have
    out = {"routes": f"{len(have)}/{len(scope)}", "extra_minipeek_routes": sorted(f"{m} {p}" for m, p in mine - set(mx))}
    if a.gaps:
        out["gaps"] = {t: [f"{m} {p}" for (m, p), tt in sorted(scope.items()) if tt == t and (m, p) not in have]
                       for t in sorted(by, key=lambda t: by[t][0] - by[t][1])}
        out["by_tag"] = {t: f"{h}/{n}" for t, (h, n) in sorted(by.items(), key=lambda x: x[1][0] - x[1][1])}
    if a.e2e:
        e = run_e2e(repo)
        out["e2e"] = f"{sum(v['pass'] for v in e.values())}/{len(e)}"
        out["e2e_runs"] = e
    out["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(out))
    return 0 if len(have) == len(scope) and (not a.e2e or all(v["pass"] for v in out.get("e2e_runs", {}).values())) else 1


if __name__ == "__main__":
    sys.exit(main())
