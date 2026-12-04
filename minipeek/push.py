"""Moving a namespace from minipeek to Mixpeek.

Two ways, and you can do both:

- **The manifest** (`push_manifest`). The exported manifest is applied with POST /v1/manifest/apply. Mixpeek builds
  the same buckets, collections, retrievers and taxonomies, seeds the objects whose blobs are URLs, and extracts them
  with its own models. Use it when what you tuned locally is the configuration.
- **The documents** (`push_documents`). Every local document is written with POST /v1/namespaces/{id}/documents/upsert,
  vectors, fields and lineage included, into the collection of the same name. No extraction runs, so it costs
  nothing to index; it is only meaningful when the local vectors come from the model the Mixpeek collection uses.

The key is read from MIXPEEK_API_KEY. Nothing is sent anywhere but the API URL you name.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from typing import Any

from .service import Service


class PushError(RuntimeError):
    pass


def _req(api: str, key: str, ns: str | None, method: str, path: str, body: Any = None, raw: bytes | None = None,
         ctype: str = "application/json", query: str = "") -> Any:
    headers = {"Authorization": f"Bearer {key}", "Content-Type": ctype}
    if ns:
        headers["X-Namespace"] = ns
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(api.rstrip("/") + path + query, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            txt = r.read()
            if not txt:
                return {}
            try:
                return json.loads(txt)
            except json.JSONDecodeError:  # a YAML or text route (the manifest export) answers as text
                return txt.decode()
    except urllib.error.HTTPError as e:
        raise PushError(f"{method} {path} -> {e.code}: {e.read().decode()[:1500]}") from None


def push_manifest(svc: Service, ns_name: str, api: str, key: str | None = None, target: str | None = None,
                  dry_run: bool = False, mode: str = "create_missing", seed: bool = True) -> dict:
    key = key or os.environ["MIXPEEK_API_KEY"]
    ns = svc.ns(ns_name)
    text = svc.export_manifest(ns, seed=seed)
    if target and target != ns.name:
        text = text.replace(f"default: {ns.name}\n", f"default: {target}\n", 1)
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"manifest_file\"; filename=\"manifest.yaml\"\r\n"
            f"Content-Type: application/x-yaml\r\n\r\n").encode() + text.encode() + f"\r\n--{boundary}--\r\n".encode()
    q = f"?mode={mode}" + ("&dry_run=true" if dry_run else "")
    return _req(api, key, None, "POST", "/v1/manifest/apply", raw=body, ctype=f"multipart/form-data; boundary={boundary}",
                query=q)


def vector_names(api: str, key: str, ns: str, collection: str) -> dict[str, str]:
    """Local vector name -> the vector index name the Mixpeek collection writes, read from the collection."""
    c = _req(api, key, ns, "GET", f"/v1/collections/{collection}")
    out = {}
    for f in c.get("vector_indexes") or c.get("features") or c.get("output_features") or []:
        uri = f.get("feature_uri") if isinstance(f, dict) else None
        name = (f.get("name") or f.get("vector_name") or f.get("index_name")) if isinstance(f, dict) else None
        if uri and name:
            out[uri.rsplit("/", 1)[-1]] = name
    for uri in c.get("feature_uris") or []:
        out.setdefault(uri.rsplit("/", 1)[-1], uri.split("://", 1)[1].replace("@", "_").replace("/", "_"))
    return out


def upsert_collections(api: str, key: str, tid: str, groups: dict[str, list[dict]], link: str,
                       names: dict[str, dict[str, str]] | None = None, batch: int = 500) -> dict:
    """Upsert documents, vectors and lineage included, into the same-named collections of namespace `tid`.
    `names` overrides, per collection, the local vector name -> Mixpeek vector index name."""
    out: dict[str, Any] = {}
    for cname, rows in groups.items():
        remote = _req(api, key, tid, "GET", f"/v1/collections/{cname}")
        cid = remote.get("collection_id")
        vmap = (names or {}).get(cname) or vector_names(api, key, tid, cname)
        docs = []
        for d in rows:
            lin = (d.get("_internal") or {}).get("lineage") or {}
            payload = {k: v for k, v in d.items() if not k.startswith("_") and k not in ("document_id", "collection_id", "score")}
            docs.append({"document_id": d["document_id"],
                         "vectors": {vmap.get(k, k): (v.tolist() if hasattr(v, "tolist") else v) for k, v in (d.get("_vectors") or {}).items()},
                         "payload": payload,
                         "provenance": {"kind": "imported", "source": "minipeek", "link": f"{link}/{cname}/{d['document_id']}"},
                         "metadata": {"minipeek_embedder": (d.get("_internal") or {}).get("embedder")},
                         "source_type": "collection" if lin.get("source_document_id") else "bucket",
                         "root_object_id": lin.get("root_object_id"), "source_object_id": lin.get("source_object_id"),
                         "source_document_id": lin.get("source_document_id")})
        sent = 0
        for i in range(0, len(docs), batch):
            _req(api, key, tid, "POST", f"/v1/namespaces/{tid}/documents/upsert", {"collection_id": cid, "documents": docs[i: i + batch]})
            sent += len(docs[i: i + batch])
        out[cname] = {"collection_id": cid, "documents": sent, "vector_names": vmap}
    return out


def push_documents(svc: Service, ns_name: str, api: str, key: str | None = None, target: str | None = None,
                   names: dict[str, dict[str, str]] | None = None, batch: int = 500) -> dict:
    """Upsert every document, vectors and lineage included, into the same-named collections of the target namespace."""
    key = key or os.environ["MIXPEEK_API_KEY"]
    ns = svc.ns(ns_name)
    tns = _req(api, key, None, "GET", f"/v1/namespaces/{target or ns.name}")
    tid = tns.get("namespace_id") or tns.get("namespace", {}).get("namespace_id")
    groups = {c["collection_name"]: ns.rows("collections", c["collection_id"]) for c in ns.list("collections")}
    return {"namespace_id": tid, "collections": upsert_collections(api, key, tid, groups, f"minipeek://{ns.name}", names, batch)}
