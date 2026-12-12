"""Give the registry's listing retriever (model_registry_search) the harvested models, keeping its contract.

    python3 registry/marketplace/registry_search_patch.py [--dry-run]

Read from the live retriever, changed in two places, and sent back by PATCH /v1/retrievers/{id}:
1. its find stage gains a second BM25 search over the harvest's collection (model_registry_hf), filtered to the models
   the judge listed. Same field (card), same query, fused with the curated cards by RRF;
2. its short projection keeps every field it answered and adds source and runtime (null for a curated card).
Every other stage (the commercial, kind, size and runnable filters, the top 5) is left as it is, and nothing runs a
model: the stages are BM25, attribute filters, a limit and json_transform, so the retriever needs no Ray Serve.
The stages sent are written to registry_search.stages.json beside this file. The key is read from the file
MIXPEEK_API_KEY_FILE names, else MIXPEEK_API_KEY.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com")
NS = "mixpeek-operations"
HERE = Path(__file__).resolve().parent
HARVEST = "model_registry_hf"
MODEL_FREE = {"feature_search", "attribute_filter", "limit", "json_transform"}


def key() -> str:
    if os.environ.get("MIXPEEK_API_KEY_FILE"):  # a named file wins over a key left in the environment
        return Path(os.environ["MIXPEEK_API_KEY_FILE"]).read_text().strip().strip('"')
    return os.environ["MIXPEEK_API_KEY"]


def call(method: str, path: str, body=None):
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {key()}", "X-Namespace": NS,
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def find_id(kind: str, name: str) -> str:
    rows, page = [], 1
    while True:  # the list pages (page_size up to 100)
        st, out = call("POST", f"/v1/{kind}/list?page={page}&page_size=100", {})
        rows += out.get("results") or []
        if not (out.get("pagination") or {}).get("next_page"):
            break
        page += 1
    row = next(x for x in rows if x.get(f"{kind[:-1]}_name") == name)
    return row[f"{kind[:-1]}_id"]


def changed(stages: list[dict], hf_cid: str) -> list[dict]:
    out = []
    for s in stages:
        cfg = s.get("config") or {}
        stage = {"stage_name": s["stage_name"], "stage_type": s.get("stage_type"), "stage_id": cfg.get("stage_id") or s.get("stage_id"),
                 "parameters": copy.deepcopy(cfg.get("parameters") or s.get("parameters") or {})}
        if cfg.get("run_if") or s.get("run_if"):
            stage["run_if"] = cfg.get("run_if") or s.get("run_if")
        p = stage["parameters"]
        if stage["stage_id"] == "feature_search":
            searches = [x for x in p.get("searches") or [] if hf_cid not in (x.get("collection_identifiers") or [])]
            curated = searches[0]
            searches.append({**copy.deepcopy(curated), "collection_identifiers": [hf_cid],
                             "filters": {"AND": [{"field": "listed", "operator": "eq", "value": True}]}})
            p["searches"] = searches
        if stage["stage_id"] == "json_transform" and '"source":' not in p.get("template", ""):
            t = p["template"].rstrip()
            assert t.endswith("}"), "the projection is one JSON object"
            p["template"] = (t[:-1] + ', "source": {{ DOC.source | default(none) | tojson }}, '
                             '"runtime": {{ DOC.runtime | default(none) | tojson }}}')
        out.append(stage)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    rid = find_id("retrievers", "model_registry_search")
    hf_cid = find_id("collections", HARVEST)
    st, r = call("GET", f"/v1/retrievers/{rid}")
    stages = changed(r["stages"], hf_cid)
    assert {s["stage_id"] for s in stages} <= MODEL_FREE, "the listing must run no model"
    cols = list(dict.fromkeys(list(r.get("collection_identifiers") or r.get("collection_ids") or []) + [hf_cid]))
    (HERE / "registry_search.stages.json").write_text(json.dumps({"collection_identifiers": cols, "stages": stages}, indent=1) + "\n")
    print("stages", [s["stage_name"] for s in stages], "collections", cols)
    if a.dry_run:
        return 0
    st, out = call("PATCH", f"/v1/retrievers/{rid}", {"collection_identifiers": cols, "stages": stages})
    print("patch", st, (out.get("error") or {}).get("message", "")[:500])
    return 0 if st < 300 else 1


if __name__ == "__main__":
    sys.exit(main())
