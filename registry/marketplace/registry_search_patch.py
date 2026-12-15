"""Apply registry_search.stages.json to the registry's listing retriever (model_registry_search), keeping its contract.

    python3 registry/marketplace/registry_search_patch.py [--dry-run] [--retriever NAME]

The file beside this script is the retriever as it should run: its collections, its stages and the inputs it adds.
A collection written as "<name>" is looked up by name in the namespace (model_registry_cards_v2 -> its id). The
live retriever is read first, and the PATCH /v1/retrievers/{id} sends:
1. collection_identifiers and stages from the file;
2. input_schema: the live inputs plus the file's input_schema_added (PATCH accepts a new optional input, and refuses
   removing or retyping one, so every input a caller sends today keeps working).

Nothing runs a model: every stage is BM25, an attribute filter, a dedup, a limit or json_transform, so the retriever
needs no Ray Serve. The key is read from the file MIXPEEK_API_KEY_FILE names, else MIXPEEK_API_KEY.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com")
NS = os.environ.get("MIXPEEK_NAMESPACE", "mixpeek-operations")
HERE = Path(__file__).resolve().parent
SPEC = HERE / "registry_search.stages.json"
HARVEST = "model_registry_hf"
MODEL_FREE = {"feature_search", "attribute_filter", "deduplicate", "limit", "json_transform"}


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


def resolved(spec: dict, ids: dict[str, str]) -> dict:
    """The spec with every "<name>" collection replaced by its id."""
    text = json.dumps(spec)
    for name in set(re.findall(r'"<([a-z0-9_]+)>"', text)):
        ids.setdefault(name, find_id("collections", name))
        text = text.replace(f'"<{name}>"', json.dumps(ids[name]))
    return json.loads(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retriever", default="model_registry_search", help="name of the retriever to patch (a clone, "
                                                                          "to try the stages first)")
    a = ap.parse_args(argv)
    rid = find_id("retrievers", a.retriever)
    ids = {HARVEST: find_id("collections", HARVEST)}
    spec = resolved(json.loads(SPEC.read_text()), ids)
    stages = spec["stages"]
    assert {s["stage_id"] for s in stages} <= MODEL_FREE, "the listing must run no model"
    st, r = call("GET", f"/v1/retrievers/{rid}")
    schema = dict(r.get("input_schema") or {})
    for k, v in (spec.get("input_schema_added") or {}).items():
        # a new optional input, or a new description on one already there (PATCH accepts both; it refuses a retype)
        schema[k] = {**schema[k], "description": v.get("description")} if k in schema else {"required": False, **v}
    body = {"collection_identifiers": spec["collection_identifiers"], "stages": stages, "input_schema": schema}
    print("stages", [s["stage_name"] for s in stages], "collections", body["collection_identifiers"],
          "inputs", list(schema))
    if a.dry_run:
        print(json.dumps(body, indent=1))
        return 0
    st, out = call("PATCH", f"/v1/retrievers/{rid}", body)
    print("patch", st, (out.get("error") or {}).get("message", "")[:500])
    return 0 if st < 300 else 1


if __name__ == "__main__":
    sys.exit(main())
