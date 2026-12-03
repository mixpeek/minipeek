"""A namespace as MVS datasets: the open layer of the MVS format (github.com/mixpeek/mvs-format, spec 0.1).

Every checkpoint (the end of a batch, a cluster run, an upsert, a manifest apply) writes one immutable version:

    <namespace>/
      CURRENT                       the name of the newest version
      versions/<version>/           an MVS dataset, written once and never changed
        manifest.json               format mvs-dataset 0.1: every file with role, rows, bytes and SHA-256, the
                                    dataset digest, the feature declarations, and the Mixpeek manifest under extra
        assets.parquet              one row per bucket object
        segments.parquet            one row per document; layer is its collection, parent_segment_id its parent
        features/<name>.parquet     one file per embedding: segment_id, vector (fixed_size_list<float32>[dim])
        relations.parquet           derived_from, member_of_cluster, labeled_by
        clusters.parquet            one row per cluster of a run
        labels.parquet              one row per (segment, taxonomy field)
        collections/<name>.parquet  the collection as SQL rows (document_id, collection_id, fields, _internal,
                                    _vectors, _extra), hard-linked from minipeek's working copy, so not copied
        mixpeek-manifest.yaml       the namespace's Mixpeek manifest, for a one-step deploy

Any Parquet reader opens a version with nothing of ours installed: DuckDB, Polars, Spark, Trino, pandas, an Iceberg
table registered over the files. `python -m mvs_format validate <dir>` checks one against the spec. The MVS storage
format is documented at https://docs.mixpeek.com/vector-store/storage-format.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

FORMAT, FORMAT_VERSION = "mvs-dataset", "0.1"
KEEP_VERSIONS = int(os.environ.get("MINIPEEK_KEEP_VERSIONS") or 5)
MEDIA = {"video": "video", "image": "image", "gif": "image", "audio": "audio", "text": "text", "string": "text",
         "pdf": "document", "document": "document"}

TS = pa.timestamp("us", tz="UTC")
REGION = pa.struct([("x0", pa.float64()), ("y0", pa.float64()), ("x1", pa.float64()), ("y1", pa.float64())])
SCHEMAS = {
    "assets": pa.schema([("asset_id", pa.string()), ("media_type", pa.string()), ("uri", pa.string()),
                         ("content_digest", pa.string()), ("size_bytes", pa.int64()), ("created_at", TS),
                         ("text", pa.string()), ("thumbnail_path", pa.string()), ("metadata", pa.string()),
                         ("x_bucket_id", pa.string())]),
    "segments": pa.schema([("segment_id", pa.string()), ("asset_id", pa.string()), ("parent_segment_id", pa.string()),
                           ("layer", pa.string()), ("start_ms", pa.int64()), ("end_ms", pa.int64()), ("region", REGION),
                           ("text", pa.string()), ("thumbnail_path", pa.string()), ("extractor", pa.string()),
                           ("extractor_version", pa.string()), ("fields", pa.string()), ("x_collection_id", pa.string())]),
    "relations": pa.schema([("src_id", pa.string()), ("dst_id", pa.string()), ("type", pa.string()),
                            ("start_ms", pa.int64()), ("end_ms", pa.int64()), ("source", pa.string())]),
    "clusters": pa.schema([("cluster_key", pa.string()), ("run_id", pa.string()), ("cluster_id", pa.string()),
                           ("label", pa.string()), ("summary", pa.string()), ("keywords", pa.list_(pa.string())),
                           ("size", pa.int64()), ("x", pa.float64()), ("y", pa.float64()), ("centroid", pa.list_(pa.float32()))]),
    "labels": pa.schema([("segment_id", pa.string()), ("field", pa.string()), ("value", pa.string()),
                         ("taxonomy_id", pa.string()), ("confidence", pa.float32())]),
}
TABLES = ("assets", "segments", "relations", "clusters", "labels")
_SEGMENT_KEYS = {"document_id", "collection_id", "root_object_id", "source_object_id", "source_document_id",
                 "start_time", "end_time", "duration", "fps", "width", "height", "source_video_url", "video_segment_url",
                 "score", "text", "description", "json_output"}
_OBJECT_KEYS = {"object_id", "bucket_id", "blobs", "edges", "metadata", "created_at"}


def _ms(v: Any) -> int | None:
    return int(round(float(v) * 1000)) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _json(v: Any) -> str | None:
    return None if not v else json.dumps(v, default=str, sort_keys=True)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _uri(ref: Any) -> str | None:
    """A blob reference as a URI with no signature: a local path becomes file://; query strings that sign are dropped."""
    if not isinstance(ref, str) or not ref:
        return None
    if ref.startswith(("http://", "https://")):
        base, _, q = ref.partition("?")
        keep = [kv for kv in q.split("&") if kv and not re.match(r"(?i)(x-amz-|x-goog-|signature|sig|token|expires)", kv)]
        return base + ("?" + "&".join(keep) if keep else "")
    if ref.startswith(("s3://", "gs://", "file://", "hf://", "data:")):
        return None if ref.startswith("data:") else ref
    return Path(ref).expanduser().resolve().as_uri()


def _feature_file(uri: str) -> str:
    return "features/" + re.sub(r"[^A-Za-z0-9._-]+", "_", uri.split("://", 1)[-1]).strip("_") + ".parquet"


def tables(ns) -> tuple[dict[str, list[dict]], dict[str, dict], dict[str, list[dict]]]:
    """(the five row tables, feature declarations, feature rows per feature URI) for a namespace."""
    t: dict[str, list[dict]] = {k: [] for k in TABLES}
    decl: dict[str, dict] = {}
    frows: dict[str, list[dict]] = {}
    for b in ns.list("buckets"):
        types = {k: (v.get("type") if isinstance(v, dict) else v) for k, v in ((b.get("bucket_schema") or {}).get("properties") or {}).items()}
        for o in ns.rows("buckets", b["bucket_id"]):
            blobs = o.get("blobs") or []
            media = next((bl for bl in blobs if bl.get("type") not in ("text", "string", None)), None)
            text = next((bl.get("data") for bl in blobs if bl.get("type") in ("text", "string")), None)
            size = None
            if media and isinstance(media.get("data"), str) and not media["data"].startswith(("http://", "https://")):
                p = Path(media["data"]).expanduser()
                size = p.stat().st_size if p.is_file() else None
            meta = {k: v for k, v in o.items() if k not in _OBJECT_KEYS and types.get(k) not in ("video", "image", "audio", "pdf", "document", "text")}
            created = o.get("created_at")
            t["assets"].append({"asset_id": o["object_id"], "media_type": MEDIA.get((media or {}).get("type") or ("text" if text else ""), "other"),
                                "uri": _uri((media or {}).get("data")), "content_digest": None, "size_bytes": size,
                                "created_at": datetime.fromtimestamp(created, timezone.utc) if isinstance(created, (int, float)) else None,
                                "text": text, "thumbnail_path": None, "metadata": _json(meta), "x_bucket_id": o.get("bucket_id")})
    asset_ids = {a["asset_id"] for a in t["assets"]}
    tax_by_field = {tx.get("target_field") or "taxonomy": tx["taxonomy_id"] for tx in ns.list("taxonomies")}
    for c in ns.list("collections"):
        fe = c.get("feature_extractor") or {}
        names = {v["name"]: v["feature_uri"] for v in c.get("vector_indexes") or []}
        for d in ns.rows("collections", c["collection_id"]):
            fields = {k: v for k, v in d.items() if not k.startswith("_") and k not in _SEGMENT_KEYS}
            text = d.get("text") if isinstance(d.get("text"), str) else d.get("description")
            asset = d.get("root_object_id") if d.get("root_object_id") in asset_ids else None
            parent = d.get("source_document_id")
            s, e = _ms(d.get("start_time")), _ms(d.get("end_time"))
            if (s is None) != (e is None):
                s = e = None
            t["segments"].append({"segment_id": d["document_id"], "asset_id": asset, "parent_segment_id": parent,
                                  "layer": c["collection_name"], "start_ms": s, "end_ms": e, "region": None,
                                  "text": text if isinstance(text, str) else None, "thumbnail_path": None,
                                  "extractor": fe.get("feature_extractor_name"), "extractor_version": fe.get("version", "v1"),
                                  "fields": _json(fields), "x_collection_id": c["collection_id"]})
            dst = parent or asset
            if dst:
                t["relations"].append({"src_id": d["document_id"], "dst_id": dst, "type": "derived_from",
                                       "start_ms": s, "end_ms": e, "source": c["collection_name"]})
            for name, vec in (d.get("_vectors") or {}).items():
                uri = names.get(name, f"minipeek://{c['collection_name']}/{name}")
                arr = vec.tolist() if hasattr(vec, "tolist") else list(vec)
                frows.setdefault(uri, []).append({"segment_id": d["document_id"], "vector": [float(x) for x in arr]})
                decl.setdefault(uri, {"feature_uri": uri, "kind": "dense", "dim": len(arr), "element_type": "float32",
                                      "metric": "cosine", "model": name, "table": _feature_file(uri)})
            for field, tid in tax_by_field.items():
                val = d.get(field)
                if isinstance(val, dict) and val.get("label") is not None:
                    sc = val.get("score")
                    t["labels"].append({"segment_id": d["document_id"], "field": field, "value": str(val["label"]), "taxonomy_id": tid,
                                        "confidence": max(0.0, min(1.0, float(sc))) if isinstance(sc, (int, float)) else None})
                    t["relations"].append({"src_id": d["document_id"], "dst_id": tid, "type": "labeled_by", "start_ms": None, "end_ms": None, "source": tid})
    for cl in ns.list("clusters"):
        run = cl.get("last_run") or {}
        cents = run.get("centroids") or []
        for i, g in enumerate(run.get("groups") or []):
            key = f"{run.get('run_id')}/{g['cluster_id']}"
            t["clusters"].append({"cluster_key": key, "run_id": run.get("run_id"), "cluster_id": g["cluster_id"], "label": g.get("label"),
                                  "summary": None, "keywords": None, "size": g.get("num_members"), "x": None, "y": None,
                                  "centroid": [float(x) for x in cents[i]] if i < len(cents) else None})
            for did in g.get("member_document_ids") or []:
                t["relations"].append({"src_id": did, "dst_id": key, "type": "member_of_cluster", "start_ms": None, "end_ms": None, "source": run.get("run_id")})
    return t, decl, frows


def dataset_digest(tables_: dict) -> str:
    text = "".join(f"{p}\t{tables_[p]['sha256']}\n" for p in sorted(tables_))
    return hashlib.sha256(text.encode()).hexdigest()


def _role(rel: str) -> str:
    if rel.startswith("features/"):
        return "features"
    if rel.startswith("collections/"):
        return "collection"
    return rel.split(".", 1)[0]


def write(ns, out: Path, mixpeek_manifest: str | None, version: str) -> dict:
    """Write one dataset version into `out`, a new directory. Collection tables are hard-linked from the working copy
    (falling back to a copy across filesystems)."""
    from . import __version__

    out.mkdir(parents=True, exist_ok=False)
    t, decl, frows = tables(ns)
    files: dict[str, dict] = {}

    def record(rel: str, extra: dict | None = None) -> None:
        p = out / rel
        files[rel] = {"role": _role(rel), "rows": pq.read_metadata(p).num_rows, "bytes": p.stat().st_size, "sha256": _sha(p), **(extra or {})}

    for name in TABLES:
        pq.write_table(pa.Table.from_pylist(t[name], schema=SCHEMAS[name]), out / f"{name}.parquet")
        record(f"{name}.parquet")
    for uri, rows in frows.items():
        rel = decl[uri]["table"]
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema([("segment_id", pa.string()), ("vector", pa.list_(pa.float32(), decl[uri]["dim"]))])
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), out / rel)
        record(rel, {"feature_uri": uri})
    for c in ns.list("collections"):
        src = ns.dir / ".minipeek" / "collections" / f"{c['collection_name']}.parquet"
        if src.exists():
            rel = f"collections/{c['collection_name']}.parquet"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, out / rel)
            except OSError:
                shutil.copy2(src, out / rel)
            record(rel)
    if mixpeek_manifest:
        (out / "mixpeek-manifest.yaml").write_text(mixpeek_manifest)
    man = {"format": FORMAT, "format_version": FORMAT_VERSION, "dataset_id": ns.name, "version": version,
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
           "required_features": [], "optional_features": [], "time_unit": "ms", "tables": files,
           "dataset_digest": dataset_digest(files), "features": list(decl.values()),
           "producer": {"name": "minipeek", "version": __version__},
           "extra": {"mixpeek_manifest": "mixpeek-manifest.yaml" if mixpeek_manifest else None,
                     "mixpeek_manifest_sha256": _sha(out / "mixpeek-manifest.yaml") if mixpeek_manifest else None}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str) + "\n")
    return man


def new_version_name() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def checkpoint(ns, mixpeek_manifest: str | None) -> Path:
    """A new version under <namespace>/versions/, then CURRENT points at it; versions beyond the last
    MINIPEEK_KEEP_VERSIONS (default 5) are removed oldest first."""
    root = ns.dir / "versions"
    v = new_version_name()
    d = root / v
    write(ns, d, mixpeek_manifest, v)
    tmp = ns.dir / "CURRENT.tmp"
    tmp.write_text(v + "\n")
    os.replace(tmp, ns.dir / "CURRENT")
    for old in sorted(p for p in root.iterdir() if p.is_dir())[:-KEEP_VERSIONS]:
        shutil.rmtree(old, ignore_errors=True)
    return d


def current(ns) -> Path | None:
    p = ns.dir / "CURRENT"
    return ns.dir / "versions" / p.read_text().strip() if p.exists() else None


def export_version(ns, root: Path, mixpeek_manifest: str | None) -> Path:
    """A version directory under any root, for sharing: the same as a checkpoint, written outside the namespace."""
    v = new_version_name()
    d = Path(root) / v
    d.parent.mkdir(parents=True, exist_ok=True)
    write(ns, d, mixpeek_manifest, v)
    return d
