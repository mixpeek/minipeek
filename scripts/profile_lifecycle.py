#!/usr/bin/env python3
"""Time and measure one pass of the local lifecycle, phase by phase: where minipeek spends wall time, CPU,
memory, processes and disk while you iterate.

    python3 scripts/profile_lifecycle.py [--videos 4] [--queries 40] [--out profile.json]

Phases: decompose (apply the ads manifest with generated videos: 4 layers, one of them cut from another), query
(every retriever, many times), eval, tune, export, re-apply into a fresh namespace. For each: wall seconds, CPU
seconds, peak RSS so far, child processes started (ffmpeg), and the store's size on disk.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tests")]

import yaml  # noqa: E402

SPAWNS = {"n": 0}
_real_run = subprocess.run


def counting_run(*a, **k):
    SPAWNS["n"] += 1
    return _real_run(*a, **k)


def rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024) if sys.platform == "darwin" else r / 1024, 1)


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=int, default=4)
    ap.add_argument("--queries", type=int, default=40)
    ap.add_argument("--out", default="profile.json")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="minipeek-profile-"))
    os.environ.setdefault("MINIPEEK_EMBEDDINGS", "hash")
    os.environ["MINIPEEK_HOME"], os.environ["MINIPEEK_CACHE"] = str(tmp / "store"), str(tmp / "cache")
    t0 = time.perf_counter()
    import minipeek  # noqa: E402
    from conftest import make_video  # noqa: E402
    from minipeek.evaluate import evaluate, tune  # noqa: E402

    import_s = round(time.perf_counter() - t0, 3)
    subprocess.run = counting_run
    colors = ["red", "blue", "green", "white", "black", "yellow", "purple", "gray"]
    vids = [make_video(tmp / f"v{i}.mp4", colors[i % 8: i % 8 + 3] or colors[:3]) for i in range(a.videos)]
    SPAWNS["n"] = 0
    m = yaml.safe_load((HERE / "examples" / "ads.manifest.yaml").read_text())
    m["collections"].append({"name": "scene_windows", "namespace": "${{ params.namespace }}", "source": {"type": "collection", "collection": "ad_scenes"},
                             "feature_extractor": {"feature_extractor_name": "multimodal_extractor", "version": "v1",
                                                   "field_passthrough": [{"source_path": "asset_id"}],
                                                   "parameters": {"split_method": "time", "time_split_interval": 1, "run_multimodal_embedding": True}}})
    titles = ["Fifty percent off your first box", "How my dog got her energy back", "Free delivery this week only", "A chef's story about fresh food",
              "Save on your first order today", "Our cat finally eats dinner", "Two boxes for the price of one", "Why fresh beats kibble"]
    m["seed"] = [{"bucket": "ads", "objects": [{"blobs": {"video": str(v)}, "asset_id": f"A{i}", "title": titles[i % 8]} for i, v in enumerate(vids)]}]
    text = yaml.safe_dump(m, sort_keys=False)
    svc = minipeek.local()
    phases = []

    def phase(name, fn):
        s0, c0, t = SPAWNS["n"], time.process_time(), time.perf_counter()
        out = fn()
        phases.append({"phase": name, "wall_s": round(time.perf_counter() - t, 3), "cpu_s": round(time.process_time() - c0, 3),
                       "child_processes": SPAWNS["n"] - s0, "peak_rss_mb": rss_mb(), "store_bytes": du(tmp / "store"),
                       "cache_bytes": du(tmp / "cache")})
        return out

    r = phase("decompose", lambda: svc.apply_manifest(text))
    docs = r["seed_batches"][0]["documents_written"]
    ns = svc.ns("ads-demo")
    qs = ["a red screen", "percent off", "a dog story", "free delivery", "fresh food", "a cat", "white", "black"]
    phase("query", lambda: [svc.execute(ns, ret, {"inputs": {"query": qs[i % len(qs)], "after": 1}})
                            for i in range(a.queries) for ret in ("segment_to_ad", "titles", "scenes_after")])
    ds = {"dataset_name": "profile", "relevance_field": "asset_id",
          "queries": [{"query_id": f"q{i}", "query_input": {"query": t}, "relevant_documents": [f"A{i}"]} for i, t in enumerate(titles[: a.videos])]}
    phase("eval", lambda: evaluate(svc, ns, "titles", ds))
    phase("tune", lambda: tune(svc, ns, "titles", ds, log=lambda *_: None))
    exported = phase("export", lambda: svc.export_manifest(ns))
    back = yaml.safe_load(exported)
    back["parameters"][0]["default"] = "ads-again"
    back["seed"] = m["seed"]
    phase("reapply", lambda: svc.apply_manifest(yaml.safe_dump(back, sort_keys=False)))
    rec = {"videos": a.videos, "documents": docs, "queries": a.queries * 3, "import_s": import_s, "embedder": os.environ["MINIPEEK_EMBEDDINGS"],
           "phases": phases, "query_ms_each": round(phases[1]["wall_s"] * 1000 / (a.queries * 3), 2)}
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(f"import {import_s}s; documents {docs}")
    for p in phases:
        print(f"{p['phase']:>10}: {p['wall_s']:7.3f}s wall {p['cpu_s']:7.3f}s cpu {p['child_processes']:4d} procs "
              f"{p['peak_rss_mb']:7.1f} MB peak  store {p['store_bytes'] / 1e6:.2f} MB  cache {p['cache_bytes'] / 1e6:.2f} MB")
    print(f"query: {rec['query_ms_each']} ms each")


if __name__ == "__main__":
    main()
