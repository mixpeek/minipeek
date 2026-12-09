#!/usr/bin/env python3
"""The parity scoreboard (Ethan 12-08 19:23): every axis measured the same way each run, appended to docs/scoreboard.json.

    python scripts/scoreboard.py [--mixpeek ~/Dev/mixpeek] [--note "what changed"] [--quick]

Each measurement runs in a fresh process, so its time and peak memory are its own. Axes:

  parity       in-scope Mixpeek routes served, and steps of Mixpeek's dev e2e that pass against minipeek
  speed        import time (core, server), cold start to /healthz, stop
  resources    peak RSS of the idle server; installed dependency count
  models       load time and peak RSS per local model (ONNX session + first encode)
  indexing     texts per second into a MiniLM collection (500 texts), its peak RSS
  retrieval    p50 / p95 ms of a dense + BM25 retriever over those texts (100 queries)
  decomposition  seconds per explore variant and the winner's held-out score on a fixed set (synth_long, MiniLM)

docs/scoreboard.json keeps every run; scripts/parity_goal.py reads it.
"""
from __future__ import annotations

import os as _os
_os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")  # Mixpeek's own run: its API calls are internal traffic (minipeek/traffic.py)
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
BOARD = ROOT / "docs" / "scoreboard.json"


def _child(code: str, env: dict | None = None, timeout: int = 900) -> dict:
    """Run `code` in a fresh interpreter; it prints one JSON line. Adds its peak RSS (MB) and wall seconds."""
    wrap = ("import json,resource,sys,time\nt0=time.time()\n" + code +
            "\nout['peak_mb']=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1<<20 if sys.platform=='darwin' else 1<<10),1)"
            "\nout.setdefault('wall_s',round(time.time()-t0,3))\nprint(json.dumps(out))")
    p = subprocess.run([PY, "-c", wrap], cwd=ROOT, capture_output=True, text=True, timeout=timeout,
                       env={**os.environ, "MINIPEEK_REGISTRY": "off", **(env or {})})
    try:
        return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": (p.stderr or p.stdout).strip().splitlines()[-1:] or ["no output"]}


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


FASTER_IS_HIGHER = ("texts_per_s", "pairs_per_s")


def best_of(fn, n: int) -> dict:
    """Run a measurement n times and keep, per number, its best: the lowest time, the highest throughput; memory
    (peak_mb) is the median. On a machine shared by many workers, contention only ever makes a run slower, so the
    best of n is the closest reading of the code's own cost (scoreboard runs 4-6 swung over 50% with the load)."""
    import statistics

    runs = [fn() for _ in range(n)]

    def pick(key: str, vals: list):
        nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(nums) != len(vals) or not nums:
            return vals[0]
        if key.endswith("peak_mb"):
            return statistics.median(nums)
        if key.endswith(FASTER_IS_HIGHER):
            return max(nums)
        if key.endswith(("_s", "_ms")):
            return min(nums)
        return vals[0]

    def walk(vals: list, key: str = ""):
        if all(isinstance(v, dict) for v in vals):
            return {k: walk([v.get(k) for v in vals], k) for k in vals[0]}
        return pick(key, vals)

    def spread(vals: list, key: str = ""):
        """(max - min) / min of each timing over the n repeats: the run's own noise floor."""
        if all(isinstance(v, dict) for v in vals):
            return {k: spread([v.get(k) for v in vals], k) for k in vals[0]}
        nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(nums) == len(vals) and nums and min(nums) > 0 and key.endswith(("_s", "_ms", *FASTER_IS_HIGHER)):
            return round((max(nums) - min(nums)) / min(nums), 4)
        return None

    out = walk(runs)
    out["_spread"] = spread(runs)
    return out


def speed() -> dict:
    out = {}
    import statistics

    for name, mod in (("import_core", "minipeek.service"), ("import_server", "minipeek.server")):
        rs = [_child(f"import {mod}\nout={{}}") for _ in range(3)]
        ws = [r.get("wall_s") or 0 for r in rs]
        out[f"{name}_s"] = min(ws)  # best of 3: contention only adds time
        out.setdefault("_spread", {})[f"{name}_s"] = round((max(ws) - min(ws)) / min(ws), 4) if min(ws) else None
        out[f"{name}_peak_mb"] = statistics.median(r.get("peak_mb") or 0 for r in rs)
    starts, stops = [], []
    for _ in range(3):
        st, sp, mb = _server_once()
        starts.append(st)
        stops.append(sp)
        out["idle_server_mb"] = mb
    out["cold_start_s"], out["stop_s"] = min(starts), min(stops)
    sp = out.setdefault("_spread", {})
    sp["cold_start_s"] = round((max(starts) - min(starts)) / min(starts), 4) if min(starts) else None
    sp["stop_s"] = round((max(stops) - min(stops)) / min(stops), 4) if min(stops) else None
    return out


def _server_once() -> tuple[float, float, float | None]:
    home = tempfile.mkdtemp(prefix="sb-")
    port = free_port()
    out = {}
    t0 = time.time()
    p = subprocess.Popen([PY, "-m", "minipeek.cli", "serve", "--port", str(port)], cwd=ROOT,
                         env={**os.environ, "MINIPEEK_HOME": home, "MINIPEEK_REGISTRY": "off"},
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1)
            break
        except Exception:
            time.sleep(0.02)
    out["cold_start_s"] = round(time.time() - t0, 3)
    try:
        import resource  # noqa: F401

        rss = subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True).stdout.strip()
        out["idle_server_mb"] = round(int(rss) / 1024, 1) if rss else None
    except Exception:  # noqa: BLE001
        out["idle_server_mb"] = None
    t1 = time.time()
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=30)
    out["stop_s"] = round(time.time() - t1, 3)
    return out["cold_start_s"], out["stop_s"], out.get("idle_server_mb")


def deps() -> dict:
    code = r"""
import importlib.metadata as md, re
seen, todo = set(), ['minipeek']
while todo:
    n = todo.pop()
    k = n.lower().replace('_', '-')
    if k in seen: continue
    seen.add(k)
    try: reqs = md.requires(n) or []
    except md.PackageNotFoundError: continue
    for r in reqs:
        if 'extra ==' in r: continue
        todo.append(re.split(r'[ ;<>=!~\[(]', r, 1)[0])
out = {'deps': len(seen) - 1}
"""
    return {"core_deps": _child(code).get("deps")}


MODELS = {"minilm": "all_minilm_l6_v2_v1", "e5": "multilingual_e5_large_instruct_v1", "siglip": "google_siglip_base_v1"}


def models() -> dict:
    out = {}
    for name, key in MODELS.items():
        r = _child(f"""
from minipeek import embed
t=time.time(); e=embed.OnnxEmbedder({key!r}); e.text(['warm up the session']); load=time.time()-t
t=time.time(); e.text(['a sentence about something'] * 64); enc=time.time()-t
out={{'load_s': round(load,3), 'texts_per_s': round(64/enc,1)}}""", env={"MINIPEEK_EMBEDDINGS": "onnx"})
        out[name] = r
    r = _child("""
from minipeek import embed
t=time.time(); rr=embed.reranker('BAAI__bge_reranker_v2_m3'); rr.score('q', ['warm']); load=time.time()-t
t=time.time(); rr.score('a query', ['a document about it %d' % i for i in range(32)]); enc=time.time()-t
out={'load_s': round(load,3), 'pairs_per_s': round(32/enc,1)}""")
    out["bge_reranker"] = r
    return out


def index_and_retrieve() -> dict:
    return _child(r"""
import random, tempfile, os
os.environ['MINIPEEK_HOME'] = tempfile.mkdtemp()
from minipeek.service import Service
svc = Service()
words = ('data model search vector index query cluster label video image text audio frame page answer question '
         'store fast local cloud agent retriever stage filter score rank fusion graph table field').split()
rng = random.Random(7)
texts = [' '.join(rng.choice(words) for _ in range(40)) for _ in range(500)]
m = '''version: '1.0'
namespaces: [{name: sb, feature_extractors: [{name: text_extractor, version: v1}],
  payload_indexes: [{field_name: text, type: text}]}]
buckets: [{name: b, namespace: sb, schema: {properties: {text: {type: text}}}}]
collections: [{name: c, namespace: sb, source: {type: bucket, bucket: b}, feature_extractor: {feature_extractor_name: text_extractor,
  version: v1, input_mappings: {text: text}, parameters: {embedding_model: all_minilm_l6_v2_v1}}}]
retrievers: [{name: r, namespace: sb, collections: [c], input_schema: {query: {type: text}}, stages: [{stage_name: s,
  stage_id: feature_search, stage_type: filter, parameters: {fusion: rrf, final_top_k: 10, searches: [
  {feature_uri: "mixpeek://text_extractor@v1/all_minilm_l6_v2_v1", query: {input_mode: text, value: "{{INPUT.query}}"}, top_k: 50},
  {feature_uri: "mixpeek://text_extractor@v1/all_minilm_l6_v2_v1", lexical: true, lexical_field: text, query: {input_mode: text, value: "{{INPUT.query}}"}, top_k: 50}]}}]}]
'''
assert svc.apply_manifest(m).get('success')
ns = svc.ns('sb')
svc.create_objects(ns, 'b', [{'text': x} for x in texts])
t = time.time(); svc.create_batch(ns, 'b', {'auto_submit': True}); idx = time.time() - t
n = svc.list_documents(ns, 'c', {'limit': 1})['pagination']['total']
ms = []
for i in range(100):
    q = ' '.join(rng.choice(words) for _ in range(4))
    t = time.time(); svc.execute(ns, 'r', {'inputs': {'query': q}}); ms.append((time.time() - t) * 1000)
ms.sort()
out = {'documents': n, 'index_texts_per_s': round(n / idx, 1) if idx else None, 'query_p50_ms': round(ms[50], 2),
       'query_p95_ms': round(ms[94], 2)}
""", env={"MINIPEEK_EMBEDDINGS": "onnx"})


def decomposition() -> dict:
    return _child(r"""
import sys, tempfile, os
os.environ['MINIPEEK_HOME'] = tempfile.mkdtemp()
sys.path.insert(0, 'matrix')
import build as mb
from pathlib import Path
from minipeek.service import Service
from minipeek import explore as ex
d = Path(tempfile.mkdtemp()); truth = mb.build('synth_long', d)
exs = [{'query': x['query'], 'expect': x['expect']} for x in truth]
r = ex.explore(Service(), 'find the report that answers a question', str(d / 'samples'), exs, name='sb',
               criteria={'metric': 'f2', 'k': 1, 'start': {'text_model': 'minilm'}}, max_rounds=3)
v = [x for x in r['variants'] if 'score' in x]
out = {'variants': len(v), 's_per_variant': round(r.get('seconds', 0) / max(1, len(v)), 2),
       'explore_s': r.get('seconds'), 'heldout_winner': (r.get('heldout') or {}).get('winner'),
       'heldout_round0': (r.get('heldout') or {}).get('baseline'), 'winner': r.get('winner')}
""", env={"MINIPEEK_EMBEDDINGS": "onnx"}, timeout=1800)


def parity(mixpeek: str) -> dict:
    p = subprocess.run([PY, "scripts/parity_check.py", "--mixpeek", mixpeek, "--e2e"], cwd=ROOT, capture_output=True, text=True)
    try:
        d = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": p.stderr[-300:]}
    a, b = d["routes"].split("/")
    runs = d.get("e2e_runs") or {}
    return {"routes_served": int(a), "routes_in_scope": int(b), "route_share": round(int(a) / int(b), 4),
            "invented_routes": len(d.get("extra_minipeek_routes") or []), "e2e_scripts": len(runs),
            "e2e_steps": sum(v.get("steps_passed") or 0 for v in runs.values()),
            "e2e_failed": sum(not v.get("pass") for v in runs.values()),
            "e2e_failed_at": {k: v.get("failed_at") for k, v in runs.items() if not v.get("pass")},
            "e2e_seconds": round(sum(v.get("seconds") or 0 for v in runs.values()), 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixpeek", default=os.environ.get("MIXPEEK_REPO", str(Path.home() / "Dev" / "mixpeek")))
    ap.add_argument("--note", default="")
    ap.add_argument("--quick", action="store_true", help="skip models, indexing and decomposition")
    a = ap.parse_args()
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    run = {"date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sha": sha, "note": a.note,
           "parity": parity(a.mixpeek), "speed": speed(), "resources": deps()}
    if not a.quick:
        run["models"] = best_of(models, 3)
        run["retrieval"] = best_of(index_and_retrieve, 3)
        run["method"] = "best_of_3"  # from 12-09 run 7; earlier runs took medians or one run, so they don't compare
        run["decomposition"] = decomposition()
    runs = json.loads(BOARD.read_text())["runs"] if BOARD.exists() else []
    runs.append(run)
    BOARD.write_text(json.dumps({"about": "scripts/scoreboard.py appends one run per measurement; scripts/parity_goal.py "
                                          "reads it", "runs": runs}, indent=1) + "\n")
    print(json.dumps(run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
