"""Export a namespace as .mvs, and import .mvs into Mixpeek.

    minipeek export NAMESPACE --mvs DIR
    minipeek import-mvs DIR --api https://api.mixpeek.com [--target NAMESPACE]

An export is the namespace's MVS v2 prefix, copied as it is, plus the namespace manifest beside it:

    DIR/ns/<namespace_id>/exists.json
    DIR/ns/<namespace_id>/wal/<desc(n)>.wal
    DIR/namespace.manifest.yaml

The import reads the .mvs files on their own:
1. Every commit is decoded with the v2 reader's checks (magic, version, xxh3 digest, frame CRCs, dense numbering), so
   a damaged or incomplete prefix stops the import before anything is sent.
2. namespace.manifest.yaml (or --manifest) is applied with create_missing and no seed: the namespace, buckets,
   collections, retrievers and taxonomies.
3. Every document point becomes a document in its collection (named in the point's _internal.collection_name)
   through POST /v1/namespaces/{id}/documents/upsert, with its vectors and lineage. Bucket objects (points of an
   mvs_bucket_ system collection) stay behind: their blobs are local files.
No extraction runs, so nothing is charged for indexing.
"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

from . import mvs
from .push import PushError, _req, upsert_collections

MANIFEST = "namespace.manifest.yaml"


def export(ns, manifest_text: str, out: str | Path) -> Path:
    """Copy the namespace's .mvs prefix to out/ns/<id>/ and write the manifest beside it."""
    out = Path(out)
    src = ns.plane.prefix(ns.id)
    dst = out / "ns" / ns.id
    if dst.exists():
        raise FileExistsError(f"{dst} exists; .mvs objects are written once")
    dst.mkdir(parents=True)
    shutil.copy2(src / "exists.json", dst / "exists.json")
    (dst / "wal").mkdir()
    for f in sorted((src / "wal").iterdir()):
        if mvs.undesc(f.name) is not None and f.name.endswith(".wal"):
            shutil.copy2(f, dst / "wal" / f.name)
    (out / MANIFEST).write_text(manifest_text)
    return dst


def locate(d: str | Path, namespace: str | None = None) -> tuple[mvs.Plane, str]:
    """The plane and namespace id for a directory: a plane root (holding ns/<id>/) or one namespace prefix."""
    d = Path(d)
    if (d / "exists.json").exists() or (d / "wal").is_dir():
        return mvs.Plane(d.parent.parent), d.name
    plane = mvs.Plane(d)
    ids = plane.namespaces()
    if namespace:
        if namespace not in ids:
            raise PushError(f"no namespace {namespace} under {d}/ns/ (found: {', '.join(ids) or 'none'})")
        return plane, namespace
    if len(ids) != 1:
        raise PushError(f"{d}/ns/ holds {len(ids)} namespaces ({', '.join(ids) or 'none'}); name one with --namespace")
    return plane, ids[0]


def read_points(plane: mvs.Plane, ns: str) -> dict[str, dict]:
    if plane.head(ns) == 0 and not plane.exists(ns):
        raise PushError(f"no .mvs namespace at {plane.prefix(ns)}")
    points: dict[str, dict] = {}
    try:
        for c in plane.read(ns):
            for op in c["ops"]:
                mvs.apply(points, op)
    except mvs.MvsError as e:
        raise PushError(f"the .mvs namespace doesn't read: {e}") from None
    return points


def collections_of(points: dict[str, dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for pid, p in points.items():
        internal = p["payload"].get("_internal") or {}
        name = internal.get("collection_name")
        if not name or str(internal.get("collection_id", "")).startswith("mvs_bucket_"):
            continue
        row = dict(p["payload"])
        row.setdefault("document_id", pid)
        if p["vectors"]:
            row["_vectors"] = p["vectors"]
        groups.setdefault(name, []).append(row)
    return groups


def import_dataset(d: str | Path, api: str, key: str | None = None, target: str | None = None,
                   manifest: str | Path | None = None, namespace: str | None = None, batch: int = 500) -> dict:
    key = key or os.environ["MIXPEEK_API_KEY"]
    plane, ns_id = locate(d, namespace)
    groups = collections_of(read_points(plane, ns_id))  # read and check everything before sending anything
    mpath = Path(manifest) if manifest else (plane.root / MANIFEST)
    if not mpath.exists():
        raise PushError(f"no namespace manifest at {mpath}; pass --manifest")
    import yaml

    mf = yaml.safe_load(mpath.read_text())
    for p in mf.get("parameters") or []:
        if p.get("name") == "namespace":
            target = target or p.get("default")
            p["default"] = target
    mf.pop("seed", None)
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"manifest_file\"; filename=\"m.yaml\"\r\n"
            f"Content-Type: application/x-yaml\r\n\r\n").encode() + yaml.safe_dump(mf, sort_keys=False).encode() + f"\r\n--{boundary}--\r\n".encode()
    applied = _req(api, key, None, "POST", "/v1/manifest/apply", raw=body, ctype=f"multipart/form-data; boundary={boundary}",
                   query="?mode=create_missing")
    if not applied.get("success"):  # the real cause, before a GET that would only answer 404 (studio-plg, 12-10)
        errs = applied.get("errors") or [r for r in applied.get("resources") or [] if r.get("status") == "failed"]
        raise PushError(f"the namespace manifest did not apply to {target}: "
                        + "; ".join(str(e.get("error") or e.get("message") or e) if isinstance(e, dict) else str(e)
                                    for e in errs[:10]) or str(applied)[:500])
    tns = _req(api, key, None, "GET", f"/v1/namespaces/{target}")
    tid = tns.get("namespace_id")
    return {"namespace_id": tid, "commits": plane.head(ns_id),
            "apply": {k: applied.get(k) for k in ("success", "created_count", "failed_count")},
            "collections": upsert_collections(api, key, tid, groups, f"mvs://{ns_id}", batch=batch)}


def load_mvs(svc, d: str | Path, name: str, manifest_text: str | None = None, names: dict | None = None) -> dict:
    """A .mvs export (minipeek's, or Mixpeek Cloud's per-collection tars unpacked side by side) loaded into a minipeek
    namespace `name`, every document with its vectors, unchanged. The namespace's manifest is applied first when one is
    given or sits beside the data (its collections keep their extractors and vector indexes, so searches run the same);
    a collection the manifest doesn't name becomes a passthrough collection. Returns per-collection counts; check the
    load with integrity.verify against integrity.manifest(integrity.read_mvs(d))."""
    import yaml

    from . import integrity

    d = Path(d)
    if manifest_text is None:
        # export() writes the manifest at the export's root, two levels above ns/<id>
        roots = [d] + ([d.parent.parent] if d.parent.name == "ns" else [])
        found = [p for r in roots for p in (sorted(r.glob(MANIFEST)) + sorted(r.rglob("*.manifest.yaml"))) if p.is_file()]
        manifest_text = found[0].read_text() if found else None
    groups = integrity.read_mvs(d)
    # a collection the export names only by id (a Cloud export before 12-08) takes its name from `names`
    groups = {(names or {}).get(k, k): v for k, v in groups.items()}
    if manifest_text:
        m = yaml.safe_load(manifest_text) or {}
        m.pop("seed", None)
        m["parameters"] = [{"name": "namespace", "type": "string", "default": name}]
        for n in m.get("namespaces") or []:
            n["name"] = name
        for sec in ("buckets", "collections", "retrievers", "taxonomies", "clusters", "extractors"):
            for x in m.get(sec) or []:
                if "namespace" in x:
                    x["namespace"] = name
        r = svc.apply_manifest(yaml.safe_dump(m, sort_keys=False))
        if not r.get("success"):
            raise ValueError(f"the export's manifest did not apply: {str(r.get('errors'))[:400]}")
    elif not svc.store.find_namespace(name):
        svc.create_namespace({"namespace_name": name})
    ns = svc.ns(name)
    out = {}
    for cname, rows in groups.items():
        if not ns.find("collections", cname):
            ns.put("collections", {"collection_name": cname, "source": {"type": "loaded"},
                                                     "feature_extractor": {"feature_extractor_name": "passthrough_extractor",
                                                                           "version": "v1"},
                                                     "taxonomy_applications": [], "metadata": {"loaded_from": str(d)},
                                                     "enabled": True, "vector_indexes": []})
        # vector names: Mixpeek names an index after its extractor (text_extractor_v1_embedding), minipeek after the
        # model output (multilingual_e5_large_instruct_v1); docs/PARITY.md known divergences. Until the shared core
        # names them alike, a loaded vector takes the collection's index name when that is unambiguous: one index
        # each side, or the one index of the same length
        idx = [v["name"] for v in (ns.find("collections", cname) or {}).get("vector_indexes") or []]
        docs = []
        for r in rows:
            doc = {k: v for k, v in r.items() if k != "_vectors"}
            vs = {}
            for k, v in (r.get("_vectors") or {}).items():
                vs[k] = next(iter(v.values())) if isinstance(v, dict) else v
            if idx and not set(vs) & set(idx):
                if len(vs) == 1 and len(idx) == 1:
                    vs = {idx[0]: next(iter(vs.values()))}
            doc["_vectors"] = vs
            docs.append(doc)
        svc.upsert_documents(ns, cname, docs)
        out[cname] = len(docs)
    return {"namespace": name, "collections": out}
