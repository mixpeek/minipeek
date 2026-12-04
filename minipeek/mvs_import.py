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
    except mvs.FormatError as e:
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
    tns = _req(api, key, None, "GET", f"/v1/namespaces/{target}")
    tid = tns.get("namespace_id")
    return {"namespace_id": tid, "commits": plane.head(ns_id),
            "apply": {k: applied.get(k) for k in ("success", "created_count", "failed_count")},
            "collections": upsert_collections(api, key, tid, groups, f"mvs://{ns_id}", batch=batch)}
