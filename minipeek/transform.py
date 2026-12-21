"""A collection a retriever builds (retriever_transform), by Mixpeek's rules (api/collection/transform_flows.py).

When a batch reaches the collection, the named retriever (or the deprecated inline stages) runs once over the whole
source: the source documents that meet source_filters are the first stage's input. A feature_search that comes first
searches instead, over the collections it names (collection_identifiers), else over the source. Inputs take the
retriever's defaults. Every result becomes one document, write_back_fields choosing its fields, or all of the result's
own fields when there are none.

A document's id comes from unique_id_field, else the pipeline's group_by field, else the source document's id, so
building again updates the same documents. Results that share an id make one document, the first.
"""
from __future__ import annotations

import copy
import hashlib

from .extract import ExtractError, _base
from .filters import get, matches

EXTRACTOR = {"feature_extractor_name": "_retriever_transform", "version": "v1"}
# a result's fields that are the platform's own, never copied into a built document (_SYSTEM_RESULT_FIELDS), with the
# root copies of the lineage that minipeek keeps beside them
SYSTEM_FIELDS = {"document_id", "collection_id", "internal_id", "namespace_id", "score", "scores", "created_at",
                 "updated_at", "vectors", "root_object_id", "source_object_id", "source_document_id", "level", "depth",
                 "ancestors", "edges"}


def config(value, extractor=None) -> dict:
    """A RetrieverTransformConfig as Mixpeek validates it, or ValueError with its reason."""
    if not isinstance(value, dict):
        raise ValueError("retriever_transform is an object: retriever_id, or stages, and optional write_back_fields")
    if extractor:
        raise ValueError("a collection has a feature_extractor or a retriever_transform, not both")
    if bool(value.get("retriever_id")) == bool(value.get("stages")):
        raise ValueError("retriever_transform needs exactly one of retriever_id (a saved retriever, optionally pinned "
                         "with retriever_version) or stages (deprecated inline pipeline)")
    if value.get("retriever_version") is not None:
        raise ValueError("retriever_transform.retriever_version is not available here: minipeek keeps one version of a "
                         "retriever, so leave it out to build with the current one")
    if value.get("input_mappings"):
        raise ValueError("retriever_transform.input_mappings is not available here; give the retriever's input_schema "
                         "defaults")
    key = value.get("unique_id_field")
    if key is not None:
        names = [key] if isinstance(key, str) else key
        if not isinstance(names, list) or not names or not all(isinstance(n, str) and n.strip() for n in names):
            raise ValueError("unique_id_field entries must be non-empty field names")
        if len({n.strip() for n in names}) != len(names):
            raise ValueError("unique_id_field names a field twice")
    for w in value.get("write_back_fields") or []:
        if not isinstance(w, dict) or not w.get("source_field") or not w.get("target_field"):
            raise ValueError("retriever_transform.write_back_fields entries need source_field and target_field")
    return copy.deepcopy(value)


def _field(row: dict, path: str):
    value = get(row, path)
    if value is None and "." not in path and isinstance(row.get("metadata"), dict):
        value = row["metadata"].get(path)
    return value


def _identity(row: dict, unique: list[str], group: str | None) -> str:
    own = str(row.get("document_id") or "")
    if unique:
        values = [_field(row, f) for f in unique]
        return "|".join(f"{f}={v}" for f, v in zip(unique, values)) if all(v is not None for v in values) else own
    value = _field(row, group) if group else None
    return own if value is None else str(value)


def _retriever(ns, t: dict) -> dict:
    if t.get("retriever_id"):
        r = ns.find("retrievers", t["retriever_id"])
        if r is None:
            raise ExtractError(f"retriever_transform: retriever '{t['retriever_id']}' not found")
        return r
    stages = [{**{k: v for k, v in s.items() if k != "config"}, **(s.get("config") or {})} for s in t["stages"]]
    return {"retriever_id": "adhoc", "retriever_name": "_retriever_transform", "stages": stages, "input_schema": {}}


def build(svc, ns, coll: dict) -> list[dict]:
    """The collection's documents, from its whole source."""
    from .service import ApiError

    t, src = coll["retriever_transform"], coll["source"]
    if src["type"] == "bucket":
        from .stages import BUCKET_SCOPE, scope_rows

        scope = [BUCKET_SCOPE + b for b in src["bucket_ids"]]
        rows = [d for s in scope for d in scope_rows(ns, s)]
    else:
        scope = list(src["collection_ids"])
        rows = [d for c in scope for d in ns.rows("collections", c)]
    if src.get("source_filters"):
        rows = [d for d in rows if matches(d, src["source_filters"])]
    if not rows:
        return []
    r = _retriever(ns, t)
    try:
        results = svc.run_seeded(ns, {**r, "collection_ids": scope}, [dict(d) for d in rows])
    except ApiError as e:
        raise ExtractError(f"retriever_transform: {e.message}") from e
    sources = {d["document_id"]: d for d in rows}
    group = None
    for s in r["stages"]:
        if s.get("stage_id") == "group_by":
            group = (s.get("parameters") or {}).get("group_by_field") or group or "source_object_id"
    key = t.get("unique_id_field")
    unique = sorted(k.strip() for k in ([key] if isinstance(key, str) else key or []))
    fields = t.get("write_back_fields") or []
    docs: dict[str, dict] = {}
    for x in results:
        ident = _identity(x, unique, group)
        did = "doc_" + hashlib.sha256(f"{coll['collection_id']}:{ident}".encode()).hexdigest()[:24]
        if did in docs:
            continue
        own = {w["target_field"]: _field(x, w["source_field"]) for w in fields} if fields else \
            {k: v for k, v in x.items() if k not in SYSTEM_FIELDS and not k.startswith("_")}
        # the source row gives the lineage; a result that is no source document (one a template named) has none
        base = _base(sources.get(x.get("document_id")) or {"document_id": x.get("document_id")}, coll,
                     src["type"] == "collection")
        docs[did] = {**base, **copy.deepcopy(own), "document_id": did}
    return list(docs.values())
