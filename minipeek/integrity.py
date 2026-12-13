"""An integrity guarantee for data that moves between minipeek and Mixpeek Cloud (.mvs and Parquet, either way).

Mixpeek's requirement, 12-08: exported MVS and Parquet data imported across Mixpeek and minipeek should carry an integrity
guarantee. Each export writes integrity.json beside the data: per collection, the document count and one digest per
document over

- its own fields (everything a caller wrote or an extractor produced; ids, scores and system fields such as
  _internal, created_at or provenance are left out, since each side stamps its own), as canonical JSON, and
- each vector, as float32 bytes, independent of the vector's index name (minipeek and Mixpeek name an index
  differently; the numbers must be the same),

and a collection digest over the sorted document digests. Whoever reads the data recomputes the same digests from
what it read (`verify`), so a dropped, changed or reordered document, field or vector is named, not missed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SYSTEM = {"document_id", "collection_id", "score", "_internal", "_vectors", "vectors", "metadata", "created_at",
          "updated_at", "provenance", "source_details", "source_type", "source_document_id", "lineage", "status",
          "error", "document_count", "consistency", "edges", "blobs", "last_accessed_at", "lifecycle_state",
          "soft_delete", "bucket_id", "object_id", "_score", "payload",
          # lineage: minipeek keeps it beside the fields, Mixpeek under _internal; it is each side's own bookkeeping
          "root_object_id", "source_object_id", "source_collection_id", "root_bucket_id", "source_bucket_id",
          # where each side keeps the media a document came from (a local file here, object storage on Mixpeek):
          # locations, not data, and never equal across the two (12-09 audio proof)
          "source_video_url", "video_segment_url", "thumbnail_url"}


def _canon(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _canon(v[k]) for k in sorted(v)}
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        return int(v)  # 3.0 written by one side and 3 by the other are the same value
    if isinstance(v, np.generic):
        return _canon(v.item())
    return v


def fields_of(doc: dict, keys: Iterable[str] | None = None) -> dict:
    """The document's own fields. A Mixpeek export may nest them under payload; both shapes give the same dict."""
    src = {**(doc.get("payload") or {}), **doc} if isinstance(doc.get("payload"), dict) else doc
    keep = set(keys) if keys is not None else {k for k in src if k not in SYSTEM and not k.startswith("_")}
    return {k: src.get(k) for k in sorted(keep) if src.get(k) is not None}


def vectors_of(doc: dict) -> list[str]:
    vs = doc.get("_vectors") or doc.get("vectors") or {}
    out = []
    for v in vs.values():
        if isinstance(v, dict):  # {"Dense": [...]} as the WAL writes it
            v = next(iter(v.values()), [])
        if v is None:  # a columnar copy (Parquet) carries every vector column, null where a document has none
            continue
        a = np.asarray(v, dtype=np.float32)
        out.append(hashlib.sha256(a.tobytes()).hexdigest()[:24])
    return sorted(out)


def doc_digest(doc: dict, keys: Iterable[str] | None = None) -> dict:
    f = hashlib.sha256(json.dumps(_canon(fields_of(doc, keys)), sort_keys=True, ensure_ascii=False,
                                  separators=(",", ":")).encode()).hexdigest()[:24]
    return {"fields": f, "vectors": vectors_of(doc)}


def collection_digest(rows: list[dict], keys: Iterable[str] | None = None) -> dict:
    docs = {str(r["document_id"]): doc_digest(r, keys) for r in rows if r.get("document_id") is not None}
    h = hashlib.sha256()
    for did in sorted(docs):
        d = docs[did]
        h.update(f"{did}|{d['fields']}|{','.join(d['vectors'])}\n".encode())
    return {"count": len(docs), "digest": h.hexdigest(), "documents": docs}


def manifest(collections: dict[str, list[dict]]) -> dict:
    """{collection name: rows} -> the integrity manifest written beside an export."""
    cols = {name: collection_digest(rows) for name, rows in sorted(collections.items())}
    h = hashlib.sha256("".join(f"{n}:{c['digest']}\n" for n, c in cols.items()).encode()).hexdigest()
    return {"format": "minipeek-integrity/1", "digest": h, "collections": cols}


def of_namespace(ns, system: bool = False) -> dict:
    from .signal_store import is_system

    return manifest({c["collection_name"]: ns.rows("collections", c["collection_id"]) for c in ns.list("collections")
                     if system or not is_system(c)})


def write(path: str | Path, m: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    return p


def verify(expected: dict, got: dict, collections: Iterable[str] | None = None) -> dict:
    """Compare two manifests (what was exported, what was read back): -> {"ok", "differences": [...]}. A difference
    names the collection and document and says what changed: missing, extra, fields or vectors."""
    diffs = []
    names = list(collections) if collections is not None else sorted(expected["collections"])
    for name in names:
        e = expected["collections"].get(name)
        g = (got.get("collections") or {}).get(name)
        if e is None or g is None:
            diffs.append({"collection": name, "what": "collection missing on the " + ("export" if e is None else "import") + " side"})
            continue
        ed, gd = e["documents"], g["documents"]
        for did in sorted(set(ed) - set(gd)):
            diffs.append({"collection": name, "document_id": did, "what": "missing after import"})
        for did in sorted(set(gd) - set(ed)):
            diffs.append({"collection": name, "document_id": did, "what": "not in the export"})
        for did in sorted(set(ed) & set(gd)):
            for part in ("fields", "vectors"):
                if ed[did][part] != gd[did][part]:
                    diffs.append({"collection": name, "document_id": did, "what": f"{part} differ"})
    return {"ok": not diffs, "differences": diffs[:200], "difference_count": len(diffs),
            "collections": len(names), "documents": sum(expected["collections"][n]["count"] for n in names
                                                         if n in expected["collections"])}


def read_mvs(root: str | Path) -> dict[str, list[dict]]:
    """Every document in a .mvs export directory (one namespace or Mixpeek's per-collection tars unpacked side by
    side), grouped by collection name (or collection_id when a row names no collection)."""
    from . import mvs as local

    d = Path(root)
    out: dict[str, list[dict]] = {}
    nss = [d] if (d / "exists.json").exists() else [p for p in d.rglob("exists.json")]
    for ex in nss:
        nd = ex.parent if ex.name == "exists.json" else ex
        plane = local.Plane(nd.parent.parent) if (nd / "exists.json").exists() else local.Plane(nd)
        try:  # Mixpeek's collection export names its collection in the existence record (12-08)
            about = json.loads((nd / "exists.json").read_text())
        except (OSError, ValueError):
            about = {}
        points: dict = {}
        for c in plane.read(nd.name):
            for op in c["ops"]:
                local.apply(points, op)
        for pid, p in points.items():
            row = {**(p.get("payload") or {}), "_vectors": p.get("vectors") or {}}
            row.setdefault("document_id", pid)
            name = (row.get("_internal") or {}).get("collection_name") or row.get("collection_name") or \
                (about.get("collection_name") if about.get("collection_id") in (None, row.get("collection_id")) else None) or \
                row.get("collection_id")
            if not name:  # a bucket's object, not a document
                continue
            out.setdefault(str(name), []).append(row)
    return out


def read_parquet(root: str | Path) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq

    out = {}
    for f in sorted(Path(root).glob("*.parquet")):
        if f.stem.startswith("bucket_"):
            continue
        rows = pq.read_table(f).to_pylist()
        for r in rows:
            for k in ("metadata", "_internal"):
                if isinstance(r.get(k), str):
                    try:
                        r[k] = json.loads(r[k])
                    except ValueError:
                        pass
        out[f.stem] = rows
    return out
