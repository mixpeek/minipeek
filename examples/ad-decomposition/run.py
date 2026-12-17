"""Apply a manifest written by minipeek resolve to a local minipeek with a folder of videos as its seed, and time each level.

    MINIPEEK_HOME=... MINIPEEK_PLUGINS=examples/ad-decomposition/plugins \\
        python examples/ad-decomposition/run.py VIDEOS_JSON [--only N] [--namespace ad-tree]

VIDEOS_JSON is a list of {"path", "asset_id", ...}; fields besides path are kept on each object. Prints each collection's document count and the
apply's wall time; writes run-<namespace>.json beside the manifest.
"""
import argparse
import json
import time
from pathlib import Path

import yaml

from minipeek import manifest as mf
from minipeek import plugins
from minipeek.service import Service

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos")
    ap.add_argument("--manifest", required=True, help="a manifest minipeek resolve wrote")
    ap.add_argument("--bucket", default="videos")
    ap.add_argument("--only", type=int)
    ap.add_argument("--namespace", default="ad-tree")
    ap.add_argument("--out")
    a = ap.parse_args()
    plugins.load()
    vids = json.load(open(a.videos))[: a.only]
    m = yaml.safe_load(Path(a.manifest).read_text())
    m["seed"] = [{"bucket": a.bucket, "objects": [{"blobs": {"video": v["path"]}, **{k: x for k, x in v.items() if k != "path"}}
                                                for v in vids]}]
    svc = Service()
    t0 = time.time()
    from minipeek import profile

    res = mf.apply(svc, yaml.safe_dump(m, sort_keys=False), params={"namespace": a.namespace})
    took = round(time.time() - t0, 1)
    usage = {k: round(v, 6) for k, v in profile.COUNTS.items() if k.startswith("llm")}
    ns = svc.ns(a.namespace)
    counts = {c["collection_name"]: len(ns.rows("collections", c["collection_id"])) for c in ns.list("collections")}
    out = {"videos": len(vids), "seconds": took, "documents": counts, "llm": usage,
           "seed_batches": (res.get("seed_batches") if isinstance(res, dict) else None)}
    print(json.dumps(out, indent=1, default=str))
    Path(a.out or f"run-{a.namespace}.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
