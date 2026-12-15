"""Nothing on the registry listing's path runs a model: the check, for the manifest, the native sync and live Mixpeek.

Mixpeek's decision, 12-08: no inference anywhere on this path. The path is: the discovery API serves cards (plain code,
server/shared/inference/catalog/cards.py) -> two http_api bucket syncs (native_sync.json) -> a passthrough collection
-> a lexical retriever with filters. Each function returns the problems it finds; empty means no inference.

    MIXPEEK_API_KEY=... python3 registry/marketplace/no_inference.py     # the committed files, then live Mixpeek
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from minipeek.explore_zero import FREE_EXTRACTORS, models_used  # noqa: E402

# stages that only read, filter, order or reshape what the index holds (feature_search only when lexical, which
# models_used checks)
LEXICAL_STAGES = {"feature_search", "attribute_filter", "json_transform", "limit", "sort_attribute", "sort_relevance",
                  "score_threshold", "deduplicate", "group_by", "sample", "unwind"}
# config keys that name something that runs a model, wherever they sit
MODEL_KEYS = ("model", "inference", "serve", "embedding", "vector", "deployment", "llm", "provider_model")
MAPPING_SOURCES = {"metadata", "constant", "filename_regex"}


def _model_keys(x, path="") -> list[str]:
    out = []
    if isinstance(x, dict):
        for k, v in x.items():
            p = f"{path}.{k}" if path else str(k)
            if any(w in str(k).lower() for w in MODEL_KEYS) and v not in (None, "", [], {}, False):
                out.append(f"{p} = {json.dumps(v)[:80]}")
            out += _model_keys(v, p)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out += _model_keys(v, f"{path}[{i}]")
    return out


def check_manifest(m: dict) -> list[str]:
    """The listing's manifest (seed rows aside: they are card text, which names models as words)."""
    m = {k: v for k, v in m.items() if k != "seed"}
    out = list(models_used(m))
    for r in m.get("retrievers") or []:
        for s in r.get("stages") or []:
            if s.get("stage_id") not in LEXICAL_STAGES:
                out.append(f"retriever {r.get('name')}: stage {s.get('stage_name')} ({s.get('stage_id')}) is not a lexical stage")
            for q in (s.get("parameters") or {}).get("searches") or []:
                if q.get("lexical") is not True:
                    out.append(f"retriever {r.get('name')}: search on {q.get('feature_uri')} is not lexical")
        out += [f"retriever {r.get('name')}: {p}" for p in _model_keys(r.get("stages"))]
    for c in m.get("collections") or []:
        out += [f"collection {c.get('name')}: {p}" for p in _model_keys(c.get("feature_extractor") or {})
                if not p.startswith("feature_extractor_name")]
    return out


def check_sync(spec: dict) -> list[str]:
    """native_sync.json: http_api on the public discovery API only, fields mapped from the item, nothing extracted."""
    out = []
    for s in spec.get("sources") or []:
        if not s.get("path", "").startswith("/v1/discovery/"):
            out.append(f"sync {s.get('connection_name')}: reads {s.get('path')}, not the discovery API")
        for k in ("extractor", "feature_extractor", "batch_collection_ids", "ingest_filter"):
            if k in s or k in spec:
                out.append(f"sync {s.get('connection_name')}: sets {k}")
    for s in spec.get("sources") or []:
        for t, src in (s.get("fields") or {}).items():
            if not isinstance(src, str):
                out.append(f"sync {s.get('connection_name')}: field {t} is not read from the item")
    out += [f"sync spec: {p}" for p in _model_keys({k: v for k, v in spec.items() if k != "about"})]
    return out


def check_live(api: str, key: str, ns: str = "mixpeek-operations") -> list[str]:
    """What Mixpeek runs for the listing: its retriever, the collections it reads, and the bucket's syncs."""
    import publish

    out = []
    r, _, _ = publish.call(api, key, "GET", f"/v1/retrievers/{publish.NAMES['search']}", ns=ns)
    stages = [{"stage_name": s.get("stage_name"), "stage_id": (s.get("config") or {}).get("stage_id") or s.get("stage_id"),
               "parameters": (s.get("config") or {}).get("parameters") or s.get("parameters") or {}} for s in r.get("stages") or []]
    out += check_manifest({"retrievers": [{"name": r.get("retriever_name"), "stages": stages}]})
    cols, _, _ = publish.call(api, key, "POST", "/v1/collections/list", {"limit": 100}, ns)
    wanted = set(r.get("collection_identifiers") or []) | {publish.NAMES["rows_c"]}
    for c in cols.get("results") or []:
        if c.get("collection_name") in wanted or c.get("collection_id") in wanted:
            fe = c.get("feature_extractor") or {}
            name = fe.get("feature_extractor_name")
            if name not in FREE_EXTRACTORS:
                out.append(f"collection {c.get('collection_name')}: extractor {name}")
    buckets = dict.fromkeys([publish.NAMES["rows"], json.loads((HERE / "native_sync.json").read_text())["bucket"]])
    found = []
    for b in buckets:  # the bucket native_sync.json writes, and the one before it while its syncs still run
        syn, _, _ = publish.call(api, key, "POST", f"/v1/buckets/{b}/syncs/list", {"limit": 100}, ns)
        found += syn.get("results") or []
    for s in found:
        if "/v1/discovery/" not in (s.get("source_path") or ""):
            out.append(f"bucket sync {s.get('sync_config_id')}: reads {s.get('source_path')}")
        for t, mp in ((s.get("schema_mapping") or {}).get("mappings") or {}).items():
            if (mp.get("source") or {}).get("type") not in MAPPING_SOURCES:
                out.append(f"bucket sync {s.get('sync_config_id')}: {t} from {(mp.get('source') or {}).get('type')}")
    return out


def main() -> int:
    problems = check_manifest(yaml.safe_load((HERE / "manifest.yaml").read_text()))
    problems += check_sync(json.loads((HERE / "native_sync.json").read_text()))
    key = os.environ.get("MIXPEEK_API_KEY")
    if key:
        problems += check_live(os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"), key)
    print(json.dumps({"inference": problems, "live": bool(key)}, indent=1))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
