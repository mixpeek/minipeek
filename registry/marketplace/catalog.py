"""The registry's cards, built from Mixpeek's public discovery API for a retriever that runs no model.

Each model and retriever stage becomes one row of plain fields: structured facets an attribute filter can read
(category, modalities, licence, size, CPU, availability) and text tiers a BM25 search can weight apart (name, task,
use, limits, pairs, evidence, and the whole card). Nothing is embedded, so the collection is passthrough and a search
costs no inference.

    python3 registry/marketplace/catalog.py [--from DIR] [--out registry/marketplace/cards.jsonl]

--from reads models.json and stages.json saved from /v1/discovery/models?limit=500&view=full and /v1/discovery/stages;
without it they are fetched (the discovery API needs no key).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

API = "https://api.mixpeek.com"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# The derivation lives in Mixpeek's catalog (server/shared/inference/catalog/cards.py, 12-08); minipeek/_cards.py is a
# byte-for-byte copy (explore reads cards with it too), held equal by tests/test_registry_fresh.py.
sys.path.insert(0, str(HERE.parents[1]))
from minipeek import _cards  # noqa: E402
from minipeek.traffic import mark_internal, mixpeek_headers  # noqa: E402

mark_internal()

def _get(path: str):
    with urllib.request.urlopen(urllib.request.Request(API + path, headers=mixpeek_headers()), timeout=120) as f:
        return json.loads(f.read())


ROW_DROP = ("id", "measured_text")  # the sync's item id, and text that search_text already holds


def _row(c: dict) -> dict:
    r = {k: v for k, v in c.items() if k not in ROW_DROP}
    r["card"] = r.pop("search_text")
    r["registry_hash"] = hashlib.sha256(json.dumps(r, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return r


def with_runs(models: list[dict], evidence: list[dict]) -> list[dict]:
    """Models with minipeek's runs from the evidence bucket as catalog evidence (kind minipeek_matrix), the way
    writeback.py writes them into the catalog. Used only when discovery does not serve the cards yet."""
    from writeback import item

    runs = defaultdict(list)
    for e in evidence or []:
        if e.get("kind") == "model" and e.get("dataset_id") and e.get("value") is not None and e.get("created_at"):
            runs[e["subject_id"]].append(item(e))
    out = []
    for m in models:
        items = [i for i in (m.get("evidence") or {}).get("items") or [] if i.get("kind") != "minipeek_matrix"]
        out.append({**m, "evidence": {**(m.get("evidence") or {}), "items": items + runs.get(m["id"], [])}})
    return out


def build(models: list[dict], stages: list[dict], evidence: list[dict] | None = None) -> list[dict]:
    """One row per model and stage. Discovery's own cards when it serves them (view=card, the catalog build's); else
    the same derivation here, with minipeek's runs from the evidence bucket (MIXPEEK_REGISTRY_KEY) in place of the
    catalog's write-back."""
    # discovery's cards when they come from the same rules as the copy here (a deploy behind serves fewer fields)
    probe = set(_cards.model_card({"id": "x"})) | {"pairs", "pairs_text", "search_text", "id"}
    if models and all("card" in m and probe <= set(m["card"]) for m in models):
        mcards = [m["card"] for m in models]
    else:
        mcards = list(_cards.model_cards(with_runs(models, evidence)).values())
    # each stage item carries its use snippet and how minipeek runs it (local), which the copy cannot derive: the
    # snippet is checked by Mixpeek's validators, and local comes from the catalog's minipeek_local.json
    uses = {s["stage_id"]: s.get("use") for s in stages}
    table = {"stages_refused": [s["stage_id"] for s in stages if s.get("local") == "no"],
             "stages_need_key": {s["stage_id"]: True for s in stages if s.get("local") == "needs_key"}}
    scards = _cards.stage_cards(stages, models, uses, table)
    return [_row(c) for c in mcards + scards]


def registry_evidence(api: str = API, ns: str = "model-registry") -> list[dict]:
    """minipeek's measured runs, from the registry's evidence bucket (MIXPEEK_REGISTRY_KEY; none without it)."""
    import os

    key = os.environ.get("MIXPEEK_REGISTRY_KEY")
    if not key:
        return []
    r = urllib.request.Request(f"{api}/v1/buckets/evidence/objects/list", method="POST", data=json.dumps({"limit": 1000}).encode(),
                               headers=mixpeek_headers({"Authorization": f"Bearer {key}", "X-Namespace": ns,
                                                        "Content-Type": "application/json"}))
    with urllib.request.urlopen(r, timeout=120) as f:
        return [o for o in json.loads(f.read()).get("results") or [] if o.get("subject_id") and o.get("delta") is not None]


def load(src: str | None) -> tuple[list[dict], list[dict]]:
    if src:
        p = Path(src)
        return json.loads((p / "models.json").read_text())["models"], json.loads((p / "stages.json").read_text())
    return _get("/v1/discovery/models?limit=500&view=full")["models"], _get("/v1/discovery/stages")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src")
    ap.add_argument("--out", default=str(HERE / "cards.jsonl"))
    ap.add_argument("--evidence", help="a JSON file of evidence rows; default: the registry's evidence bucket when "
                                       "MIXPEEK_REGISTRY_KEY is set")
    a = ap.parse_args(argv)
    models, stages = load(a.src)
    ev = json.loads(Path(a.evidence).read_text()) if a.evidence else registry_evidence()
    rows = build(models, stages, ev)
    Path(a.out).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(f"{len(rows)} cards ({len(models)} models, {len(stages)} stages) -> {a.out}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
