#!/usr/bin/env python3
"""How close minipeek is to Mixpeek's product surface (docs/PARITY.md). One JSON line; exit 0 only at full parity.

    python scripts/parity_check.py [--mixpeek ~/Dev/mixpeek] [--e2e] [--gaps]

routes: every operation in Mixpeek's server/openapi.json under an in-scope tag, and how many minipeek serves (same
method and path, parameters by position). --e2e also runs Mixpeek's product e2e scripts (E2E below) against a fresh
minipeek server and counts the ones that pass. --gaps lists the missing routes by tag.
"""
from __future__ import annotations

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


def run_e2e(repo: Path) -> dict:
    home = tempfile.mkdtemp(prefix="parity-")
    port = free_port()
    env = {**os.environ, "MINIPEEK_HOME": home, "MINIPEEK_REGISTRY": "off", "MINIPEEK_EMBEDDINGS": "onnx"}
    srv = subprocess.Popen([sys.executable, "-m", "minipeek.cli", "serve", "--port", str(port)], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
        for s in E2E:
            t = time.time()
            src = (repo / "server" / "scripts" / "e2e" / s).read_text()
            extra = []
            if s == "dev_e2e_test.py":
                extra = ["--no-cleanup", "--batch-timeout", "120", "--cluster-timeout", "60"]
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
            res[s] = {"pass": p.returncode == 0, "seconds": round(time.time() - t, 1),
                      "steps_passed": len(steps) - (1 if failed_at else 0), "failed_at": failed_at,
                      "tail": (p.stdout + p.stderr).strip().splitlines()[-6:]}
        return res
    finally:
        srv.terminate()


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
