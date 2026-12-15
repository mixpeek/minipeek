"""The model registry's listing contract, checked against the live marketplace listing (no key, as minipeek calls it):
for a fixed set of lookups, every result carries the contract's fields, and the curated cards a lookup found before a
change are still found after it.

    python3 registry/marketplace/contract_check.py --out before.json
    python3 registry/marketplace/contract_check.py --out after.json --against before.json

Writes each lookup's results (key, source, variants) and exits non-zero when a result lacks a contract field, or a
curated card found before is missing after, other than by being outranked into the top 5 by a harvested model or by
being folded into a returned card of its family (the listing returns one card per family and names the rest in that
card's `variants`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from minipeek import registry  # noqa: E402

CONTRACT = ("key", "kind", "subject_id", "name", "availability", "category", "summary", "license", "size_mb", "cpu_ok",
            "commercial_use", "wins", "losses")
LOOKUPS = [
    ("text embedding for semantic search", "model"), ("multilingual sentence embeddings", "model"),
    ("image embeddings for visual search", "model"), ("rerank search results", "model"),
    ("transcribe speech audio", "model"), ("detect objects in images", "model"),
    ("zero shot image classification", "model"), ("small fast english text embedding cpu", "model"),
    ("filter results by a field", "stage"), ("fuse two searches", "stage"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--against")
    a = ap.parse_args(argv)
    got, bad = {}, []
    for q, kind in LOOKUPS:
        r = registry.find(q, kind=kind)
        if r["source"] != "registry":
            bad.append(f"{q}: the listing did not answer ({r.get('error')})")
            continue
        got[q] = [{"key": x.get("key"), "source": x.get("source"), "rank": x.get("rank"), "variants": x.get("variants")}
                  for x in r["items"]]
        for x in r["items"]:
            missing = [f for f in CONTRACT if f not in x]
            if missing:
                bad.append(f"{q}: {x.get('key')} lacks {missing}")
        time.sleep(7)  # the listing allows 10 calls a minute per address
    Path(a.out).write_text(json.dumps(got, indent=1) + "\n")
    if a.against:
        before = json.loads(Path(a.against).read_text())
        for q, items in before.items():
            now = got.get(q) or []
            now_keys = {x["key"] for x in now}
            folded = {v.strip() for x in now for v in (x.get("variants") or "").split(",") if v.strip()}
            hf_now = sum(1 for x in now if x.get("source") == "huggingface")
            for x in items:
                if x["key"].split(":", 1)[-1] in folded:  # its family's card was returned, naming it as a variant
                    continue
                if x.get("source") != "huggingface" and x["key"] not in now_keys and hf_now == 0:
                    bad.append(f"{q}: curated {x['key']} found before, not after, with no harvested model in its place")
    for b in bad:
        print("FAIL", b)
    print(f"{len(got)} lookups, {sum(len(v) for v in got.values())} results, "
          f"{sum(1 for v in got.values() for x in v if x.get('source') == 'huggingface')} harvested; {len(bad)} failures")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
