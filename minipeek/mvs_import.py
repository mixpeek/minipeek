"""Import an MVS layer-1 dataset into Mixpeek, from its files alone.

    minipeek import-mvs DIR --api https://api.mixpeek.com [--target NAMESPACE]

DIR is a layer-1 dataset (manifest.json beside the tables): one minipeek wrote, or one Mixpeek's exporter wrote.
1. Every file is checked against its SHA-256 in manifest.json; a mismatch stops the import before anything is sent.
2. mixpeek-manifest.yaml is applied (create_missing, no seed), which makes the namespace, buckets, collections and
   retrievers.
3. Each segment becomes a document in its collection (named by the docs/ table it came from) through
   POST /v1/namespaces/{id}/documents/upsert: its fields, its vectors from features.parquet under the collection's
   vector index names, and its lineage from relations.parquet (derived_from), with provenance kind imported.
No extraction runs, so nothing is charged for indexing.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .push import _req, PushError


def verify(d: Path) -> dict:
    m = json.loads((d / "manifest.json").read_text())
    if m.get("format") != "mvs-dataset" or str(m.get("format_version", "")).split(".")[0] not in ("0",):
        raise PushError(f"not an MVS dataset this importer reads: format {m.get('format')!r} {m.get('format_version')!r}")
    if m.get("required_features"):
        raise PushError(f"unsupported_feature: {', '.join(m['required_features'])}")
    bad = []
    for rel, f in (m.get("tables") or {}).items():
        p = d / rel
        if not p.exists():
            bad.append(f"{rel}: missing")
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != f.get("sha256"):
            bad.append(f"{rel}: sha256 {h[:12]} != manifest {str(f.get('sha256'))[:12]}")
    if bad:
        raise PushError("the dataset doesn't match its manifest.json: " + "; ".join(bad))
    return m


def _rows(p: Path) -> list[dict]:
    return pq.read_table(p).to_pylist() if p.exists() else []


def import_dataset(d: str | Path, api: str, key: str | None = None, target: str | None = None, batch: int = 500) -> dict:
    d = Path(d)
    key = key or os.environ["MIXPEEK_API_KEY"]
    m = verify(d)
    target = target or m.get("dataset_id")
    text = (d / ((m.get("extra") or {}).get("mixpeek_manifest") or "mixpeek-manifest.yaml")).read_text()
    import yaml

    mf = yaml.safe_load(text)
    for p in mf.get("parameters") or []:
        if p.get("name") == "namespace":
            p["default"] = target
    mf.pop("seed", None)
    import uuid

    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"manifest_file\"; filename=\"m.yaml\"\r\n"
            f"Content-Type: application/x-yaml\r\n\r\n").encode() + yaml.safe_dump(mf, sort_keys=False).encode() + f"\r\n--{boundary}--\r\n".encode()
    applied = _req(api, key, None, "POST", "/v1/manifest/apply", raw=body, ctype=f"multipart/form-data; boundary={boundary}",
                   query="?mode=create_missing")
    tns = _req(api, key, None, "GET", f"/v1/namespaces/{target}")
    tid = tns.get("namespace_id")
    segments = _rows(d / "segments.parquet")
    feats: dict[str, dict[str, list[float]]] = {}
    for decl in m.get("features") or []:
        for f in _rows(d / decl["table"]):
            feats.setdefault(f["segment_id"], {})[decl["feature_uri"]] = f["vector"]
    parent = {r["src_id"]: r["dst_id"] for r in _rows(d / "relations.parquet") if r["type"] == "derived_from"}
    seg_ids = {s["segment_id"] for s in segments}
    # which docs/ table (collection name) each segment came from
    # each segment's collection: its layer (minipeek writes the collection name there)
    coll_of = {s["segment_id"]: s.get("layer") for s in segments if s.get("layer")}
    out: dict[str, Any] = {"namespace_id": tid, "apply": {k: applied.get(k) for k in ("success", "created_count", "failed_count")}, "collections": {}}
    by_coll: dict[str, list[dict]] = {}
    for s in segments:
        c = coll_of.get(s["segment_id"])
        if c:
            by_coll.setdefault(c, []).append(s)
    for cname, segs in by_coll.items():
        remote = _req(api, key, tid, "GET", f"/v1/collections/{cname}")
        cid = remote.get("collection_id")
        docs = []
        for s in segs:
            fields = json.loads(s["fields"]) if s.get("fields") else {}
            if s.get("text") is not None:
                fields.setdefault("text", s["text"])
            if s.get("start_ms") is not None:
                fields.update({"start_time": s["start_ms"] / 1000, "end_time": (s.get("end_ms") or s["start_ms"]) / 1000})
            p = parent.get(s["segment_id"])
            from_seg = p in seg_ids
            docs.append({"document_id": s["segment_id"],
                         "vectors": {uri.rsplit("/", 1)[-1]: v for uri, v in (feats.get(s["segment_id"]) or {}).items()},
                         "payload": fields,
                         "provenance": {"kind": "imported", "source": "mvs-layer1", "link": f"mvs://{m.get('dataset_id')}/{m.get('version')}"},
                         "source_type": "collection" if from_seg else "bucket",
                         "root_object_id": s.get("asset_id"),
                         **({"source_document_id": p} if from_seg else {"source_object_id": p})})
        for i in range(0, len(docs), batch):
            _req(api, key, tid, "POST", f"/v1/namespaces/{tid}/documents/upsert", {"collection_id": cid, "documents": docs[i: i + batch]})
        out["collections"][cname] = {"collection_id": cid, "documents": len(docs)}
    return out
