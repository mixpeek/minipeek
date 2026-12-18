"""Moving a namespace from minipeek to Mixpeek.

Two ways, and you can do both:

- **The manifest** (`push_manifest`). The exported manifest is applied with POST /v1/manifest/apply. Mixpeek builds
  the same buckets, collections, retrievers and taxonomies, seeds the objects whose blobs are URLs, and extracts them
  with its own models. Use it when what you tuned locally is the configuration.
- **The documents** (`push_documents`). Every local document is written with POST /v1/namespaces/{id}/documents/upsert,
  vectors, fields and lineage included, into the collection of the same name. No extraction runs, so it costs
  nothing to index; it is only meaningful when the local vectors come from the model the Mixpeek collection uses.
  It refuses, before writing any document, a vector from a stand-in embedder or the hash embedder, or one whose
  dimension differs from its Mixpeek index (contract/embeddings.json lists which embedders are compatible).

`minipeek push` runs both through cloud.push, which checks, quotes, signs up and verifies around them. The key is
read from MIXPEEK_API_KEY. Nothing is sent anywhere but the API URL you name.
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


def _embeddings() -> dict:
    from pathlib import Path

    return json.loads((Path(__file__).parent / "contract" / "embeddings.json").read_text())


def _local_dims(rows: list[dict]) -> dict[str, int]:
    """Each vector name's dimension, from the first document that carries it."""
    dims: dict[str, int] = {}
    for d in rows:
        for name, v in (d.get("_vectors") or {}).items():
            if name not in dims and v is not None and len(v):
                dims[name] = len(v)
    return dims


def incompatible_vectors(groups: dict[str, list[dict]]) -> list[str]:
    """Local vectors Mixpeek cannot take as they are, one line each, read from the documents alone.

    A stand-in embedder (contract/embeddings.json, cloud_compatible false) writes vectors in another model's space,
    and the hash embedder writes HASH_DIM-dimension vectors no Mixpeek index holds: a stand-in's 768 dimensions in place
    of the hosted model's 1408 made push --documents fail on the first image collection after the manifest half had applied.
    """
    contract = _embeddings()
    outputs = contract.get("outputs") or {}
    out = []
    for cname, rows in groups.items():
        hashed = any(((d.get("_internal") or {}).get("embedder") == "hash") for d in rows if d.get("_vectors"))
        for name, dim in sorted(_local_dims(rows).items()):
            entry = outputs.get(name.rsplit("/", 1)[-1])
            if entry is not None and not entry.get("cloud_compatible", True):
                out.append(f"collection {cname}: vector {name} ({dim} dimensions) comes from a stand-in, "
                           f"{entry.get('model')}, for {entry.get('stand_in_for') or 'the model Mixpeek runs'}")
            elif hashed:
                out.append(f"collection {cname}: vector {name} ({dim} dimensions) comes from the hash embedder "
                           "(MINIPEEK_EMBEDDINGS=hash, or no model libraries installed)")
    return out


def remote_dims(api: str, key: str, ns: str, collection: str) -> dict[str, int]:
    """Mixpeek vector index name -> its dimension, as the collection reports it (empty when it does not say)."""
    c = _req(api, key, ns, "GET", f"/v1/collections/{collection}")
    out: dict[str, int] = {}
    for f in c.get("vector_indexes") or []:
        if not isinstance(f, dict):
            continue
        name = f.get("name") or f.get("vector_name") or f.get("index_name")
        index = f.get("index") or f.get("vector_index") or {}
        dim = f.get("dimensions") or (index.get("dimensions") if isinstance(index, dict) else None)
        if name and dim:
            out[name] = int(dim)
    return out


def _req(api: str, key: str, ns: str | None, method: str, path: str, body: Any = None, raw: bytes | None = None,
         ctype: str = "application/json", query: str = "") -> Any:
    from .traffic import mixpeek_headers

    headers = mixpeek_headers({"Authorization": f"Bearer {key}", "Content-Type": ctype})
    if ns:
        headers["X-Namespace"] = ns
    if os.environ.get("MIXPEEK_LOOP"):  # a loop names itself so usage reads can attribute it
        headers["X-Mixpeek-Caller"] = os.environ["MIXPEEK_LOOP"]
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


PREEXTRACTED = ("ocr_text", "transcription")  # what a multimodal tier writes for the tiers under it to read


def preextracted(text: str) -> str:
    """A manifest whose multimodal tiers only feed the tiers under them (OCR, speech), rewritten to carry the text
    minipeek already extracted: the tier becomes a no-op (passthrough_extractor) and the bucket declares the fields
    it passes on. Mixpeek then builds it without a model key, from the documents pushed with it. A multimodal tier
    that is searched itself keeps its extractor: its vectors come from the model."""
    import yaml

    d = yaml.safe_load(text)
    searched = {c for r in d.get("retrievers") or [] for st in r.get("stages") or []
                for s in (st.get("parameters") or {}).get("searches") or [] for c in s.get("collection_identifiers") or []}
    changed = False
    for c in d.get("collections") or []:
        fe = c.get("feature_extractor") or {}
        if fe.get("feature_extractor_name") == "multimodal_extractor" and c["name"] not in searched:
            c["feature_extractor"] = {"feature_extractor_name": "passthrough_extractor", "version": "v1"}
            changed = True
    if not changed:
        return text
    for b in d.get("buckets") or []:
        props = b.setdefault("schema", {}).setdefault("properties", {})
        for f in PREEXTRACTED:
            props.setdefault(f, {"type": "text"})
    still = any((c.get("feature_extractor") or {}).get("feature_extractor_name") == "multimodal_extractor"
                for c in d.get("collections") or [])
    for n in d.get("namespaces") or []:
        fx = [x for x in n.get("feature_extractors") or [] if still or x.get("name") != "multimodal_extractor"]
        if not any(x.get("name") == "passthrough_extractor" for x in fx):
            fx.append({"name": "passthrough_extractor", "version": "v1"})
        n["feature_extractors"] = fx
    return yaml.safe_dump(d, sort_keys=False)


def _key(key: str | None) -> str:
    key = key or os.environ.get("MIXPEEK_API_KEY")
    if not key:
        raise PushError("no Mixpeek API key: set MIXPEEK_API_KEY, or run `minipeek push NAMESPACE --email EMAIL "
                        "--accept-terms` to sign up for one")
    return key


def push_manifest(svc: Service, ns_name: str, api: str, key: str | None = None, target: str | None = None,
                  dry_run: bool = False, mode: str = "create_missing", seed: bool = True, carry: bool = False) -> dict:
    """carry: the documents are pushed after, so a tier that only extracts text for the tiers under it becomes a
    no-op carrying that text (see preextracted)."""
    key = _key(key)
    ns = svc.ns(ns_name)
    text = svc.export_manifest(ns, seed=seed)
    if carry:
        text = preextracted(text)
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
    # Every collection is checked before any is written, so a refusal leaves nothing half pushed.
    problems = incompatible_vectors(groups)
    plans = {}
    for cname, rows in groups.items():
        remote = _req(api, key, tid, "GET", f"/v1/collections/{cname}")
        vmap = dict((names or {}).get(cname) or vector_names(api, key, tid, cname))
        want = remote_dims(api, key, tid, cname)
        local = _local_dims(rows)
        remote_names = set(want) | set(vmap.values())
        for name in local:
            if name in vmap or name in remote_names:
                continue
            # a local key named for minipeek's own model registration (a Hugging Face extractor's vectors live under
            # <extractor>_<version>_embedding here): with one vector on each side, it is that index
            if len(local) == 1 and len(remote_names) == 1:
                vmap[name] = next(iter(remote_names))
        for name, dim in sorted(local.items()):
            target = vmap.get(name, name)
            if remote_names and target not in remote_names:
                # refused before any write, so a vector cannot go missing on the way to an index the Mixpeek
                # collection does not have
                problems.append(f"collection {cname}: vector {name} maps to no vector index of the Mixpeek collection "
                                f"(it has {', '.join(sorted(remote_names))}); pass names= to map it")
                continue
            if target in want and want[target] != dim:
                problems.append(f"collection {cname}: vector {name} has {dim} dimensions, Mixpeek's index {target} "
                                f"has {want[target]}")
        plans[cname] = (remote, vmap)
    if problems:
        raise PushError("push --documents refused before writing any document: these vectors cannot go into the "
                        "Mixpeek collections as they are.\n  " + "\n  ".join(sorted(set(problems))) +
                        "\nPush the manifest without --documents and let Mixpeek extract those collections.")
    for cname, rows in groups.items():
        remote, vmap = plans[cname]
        cid = remote.get("collection_id")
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
        sent, dropped = 0, {}
        for i in range(0, len(docs), batch):
            r = _req(api, key, tid, "POST", f"/v1/namespaces/{tid}/documents/upsert",
                     {"collection_id": cid, "documents": docs[i: i + batch]})
            sent += len(docs[i: i + batch])
            # Mixpeek reports the payload fields it did not keep; carried into the result so a drop is seen
            for field, why in ((r or {}).get("dropped_payload_fields") or {}).items():
                dropped.setdefault(field, why)
        out[cname] = {"collection_id": cid, "documents": sent, "vector_names": vmap,
                      **({"dropped_payload_fields": dropped} if dropped else {})}
    return out


def push_documents(svc: Service, ns_name: str, api: str, key: str | None = None, target: str | None = None,
                   names: dict[str, dict[str, str]] | None = None, batch: int = 500) -> dict:
    """Upsert every document, vectors and lineage included, into the same-named collections of the target namespace."""
    key = _key(key)
    ns = svc.ns(ns_name)
    tns = _req(api, key, None, "GET", f"/v1/namespaces/{target or ns.name}")
    tid = tns.get("namespace_id") or tns.get("namespace", {}).get("namespace_id")
    from .signal_store import is_system

    groups = {c["collection_name"]: ns.rows("collections", c["collection_id"]) for c in ns.list("collections")
              if not is_system(c)}  # signal collections stay: Mixpeek keeps its own
    return {"namespace_id": tid, "collections": upsert_collections(api, key, tid, groups, f"minipeek://{ns.name}", names, batch)}
