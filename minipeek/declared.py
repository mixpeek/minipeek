"""What a collection declares: the fields its documents carry, by the rules Mixpeek's collection create stores an
output schema with, so a collection that maps a field its source does not declare is refused here as it is there.

The rules, each as Mixpeek states it:

- A collection carries its source's fields it passes through (field_passthrough, or every field with
  include_all_source_fields), and an extractor's own fields win a shared name.
- A record that writes a file writes it under the name for its type (the registry's file_fields.by_type:
  video_segment_url, thumbnail_url, audio_url). A pieces record's documents also carry start_time, end_time and
  chunk_index.
- A piece of a pieces record inherits its source's file under the name for its type, with the root's name
  (file_fields.root) and its span. A piece of a video also has thumbnail_url. A record that writes its own sound
  file inherits nothing, and a name the record writes itself is its own.
- A collection that only stores fields carries each file it stores under the name for its type as well, where one
  field holds that type.
- A record that asks a model declares its output_schema's top-level properties. A record whose writes_schema names a
  parameter declares that parameter's schema's properties.
- A collection a retriever builds (retriever_transform) declares its write_back_fields' target fields and nothing of its
  source's, or its source's fields when it names no write-back.

A collection whose extractor minipeek cannot describe (a plugin defined in code here, an extractor with no published
outputs) declares nothing known, and a collection reading it is not checked: Mixpeek checks what it can derive.
"""
from __future__ import annotations

from . import registry

_FILE_FIELDS = {"by_type": {"image": "thumbnail_url", "audio": "audio_url", "video": "video_segment_url"},
                "root": "source_video_url", "span": ["start_time", "end_time"]}
_SPAN_TYPES = ("video", "audio")
_KNOWN = {"string", "number", "integer", "boolean", "array", "object"}


_READ: dict = {}


def _published():
    """models.json's file_fields, read once per catalog file and change (the catalog is large)."""
    import os

    path = os.environ.get("MINIPEEK_REGISTRY_CATALOG") or str(registry._cache_dir() / "models.json")
    try:
        key = (path, os.stat(path).st_mtime_ns)
    except OSError:
        return None
    if key not in _READ:
        _READ.clear()
        _READ[key] = registry._catalog_file().get("file_fields")
    return _READ[key]


def file_fields() -> dict:
    """Where a document carries a file, as the registry publishes it (models.json file_fields)."""
    got = _published()
    if not isinstance(got, dict) or not isinstance(got.get("by_type"), dict):
        return _FILE_FIELDS
    return {**_FILE_FIELDS, **got}


def by_type() -> dict:
    return dict(file_fields()["by_type"])


def _type(spec) -> str | None:
    t = spec.get("type") if isinstance(spec, dict) else None
    return t if isinstance(t, str) else None


def _record(name: str | None, version: str | None) -> dict | None:
    return registry.plugin(name, version or "v1") if name else None


def _stores_only(name: str | None, rec: dict | None) -> bool:
    if name == "passthrough_extractor":
        return True
    return bool(rec) and not (rec.get("code") or rec.get("models") or rec.get("writes")
                              or "output_schema" in (rec.get("parameters") or {}))


def _asks_a_model(rec: dict | None) -> bool:
    return bool(rec) and not rec.get("code") and not rec.get("writes") and "output_schema" in (rec.get("parameters") or {})


def stored_file_fields(props: dict) -> dict:
    """{conventional name: the one field holding that file type}, for a collection that only stores fields."""
    out = {}
    for kind, name in by_type().items():
        if name in props and _type(props[name]) != kind:
            continue
        held = [f for f, s in props.items() if f != name and _type(s) == kind]
        if len(held) == 1:
            out[name] = held[0]
    return out


def _reads(rec: dict) -> list[str]:
    return [t for r in rec.get("reads") or [] for t in str(r).split("|")]


def piece_file_fields(rec: dict | None, mappings: dict, source: dict) -> dict:
    """The file fields a pieces record's collection declares beyond what it writes."""
    if not rec or not rec.get("pieces"):
        return {}
    ff = file_fields()
    names = ff["by_type"]
    own = {names[t] for t in (rec.get("writes") or {}).values() if t in names}
    if names["audio"] in own:
        return {}  # a record that writes a sound file per piece gives each piece its own media
    allowed = [t for t in dict.fromkeys(_reads(rec)) if t in _SPAN_TYPES]
    found = []
    for mapped in (mappings or {}).values():
        for name in mapped if isinstance(mapped, list) else [mapped]:
            if not isinstance(name, str):
                continue
            name = name.removeprefix("payload.")
            held = _type(source.get(name))
            if held not in allowed:
                held = next((t for t in allowed if name == names[t]), None)
            if held:
                found.append(held)
    kinds = list(dict.fromkeys(found)) or allowed
    if not kinds:
        return {}
    out = [names[k] for k in kinds if names[k] not in own]
    if "video" in kinds and names["image"] not in own:
        out.append(names["image"])
    return {n: {"type": "string", "span_of_source": True} for n in [*out, ff["root"]]}


def _schema_fields(schema) -> dict:
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict):
        return {}
    return {k: {"type": _type(v) if _type(v) in _KNOWN else "string"} for k, v in props.items() if isinstance(k, str) and k}


def _carried(fe: dict, source: dict, name: str | None, rec: dict | None) -> dict:
    """The source's fields a collection carries: every field, or the ones field_passthrough names."""
    carried: dict = {}
    include_all = fe.get("include_all_source_fields")
    if include_all is None and _stores_only(name, rec) and not fe.get("field_passthrough"):
        include_all = True  # collection create's default for a collection that only stores fields
    if include_all:
        carried.update(source)
    for fp in fe.get("field_passthrough") or []:
        fp = fp if isinstance(fp, dict) else {"source_path": fp}
        src, tgt = fp.get("source_path"), fp.get("target_path") or fp.get("source_path")
        if isinstance(tgt, str) and tgt:
            carried[tgt] = source.get(src) or {"type": "string"}
    return carried


def stored_file_fill(fe: dict, source: dict | None) -> dict:
    """{conventional name: the field to copy it from} for the documents of a collection that only stores fields:
    the names output_properties declares for it, so a document holds every file field its schema says it has.
    {} for any other collection, and where the source's fields are not known."""
    if not source:
        return {}
    name = fe.get("feature_extractor_name") or fe.get("name") or "passthrough_extractor"
    rec = _record(name, fe.get("version") or "v1")
    if not _stores_only(name, rec):
        return {}
    return stored_file_fields(_carried(fe, source, name, rec))


def source_fields(ns, src: dict, depth: int = 0) -> dict | None:
    """The fields a collection's source declares: its buckets' schema, or what its source collections declare, or
    None where minipeek cannot say."""
    if depth > 32:
        return None
    if src.get("type", "bucket") == "bucket":
        props: dict = {}
        for bid in src.get("bucket_ids") or []:
            b = ns.find("buckets", bid) or {}
            props.update(((b.get("bucket_schema") or {}).get("properties")) or {})
        return props
    if src.get("type") != "collection":
        return None
    out: dict = {}
    for cid in src.get("collection_ids") or []:
        c = ns.find("collections", cid)
        if c is None:
            return None
        up = source_fields(ns, c.get("source") or {}, depth + 1)
        mine = collection_properties(c, up) if up is not None else None
        if mine is None:
            return None
        out.update(mine)
    return out


def optional_field(ns, src: dict, field: str, depth: int = 0) -> bool:
    """Whether a field of this source may hold nothing by design: it comes from a bucket whose schema declares it
    and does not require it, carried unchanged through every collection between (or stored there under the name for
    its type). A field a collection's own extractor writes is not optional, and neither is one nothing declares."""
    if depth > 32 or not isinstance(field, str):
        return False
    if src.get("type", "bucket") == "bucket":
        specs = [((ns.find("buckets", b) or {}).get("bucket_schema") or {}).get("properties") or {} for b in src.get("bucket_ids") or []]
        held = [p[field] for p in specs if field in p]
        return bool(held) and not any(isinstance(h, dict) and h.get("required") for h in held)
    if src.get("type") != "collection" or not src.get("collection_ids"):
        return False
    for cid in src["collection_ids"]:
        c = ns.find("collections", cid)
        if c is None or isinstance(c.get("retriever_transform"), dict):
            return False
        up = source_fields(ns, c.get("source") or {}, depth + 1)
        fe = c.get("feature_extractor") or {}
        if up is None or (output_properties(fe, up) or {}).get(field) is None:
            return False
        name = fe.get("feature_extractor_name") or fe.get("name")
        carried = _carried(fe, up, name, _record(name, fe.get("version") or "v1"))
        above = field
        if field not in carried:
            above = stored_file_fill(fe, up).get(field)  # a stored file's name for its type: as optional as the file
            if above is None:
                return False
        elif output_properties(fe, up)[field] is not carried[field]:
            return False  # the extractor writes this name itself
        for fp in fe.get("field_passthrough") or []:
            fp = fp if isinstance(fp, dict) else {"source_path": fp}
            if (fp.get("target_path") or fp.get("source_path")) == above:
                above = fp.get("source_path")
        if not optional_field(ns, c.get("source") or {}, above, depth + 1):
            return False
    return True


def output_properties(fe: dict, source: dict) -> dict | None:
    """The fields a collection running feature_extractor fe over a source with these fields declares, or None when
    minipeek cannot describe its extractor."""
    from .service import _extractor_outputs

    name, ver = fe.get("feature_extractor_name") or fe.get("name"), fe.get("version") or "v1"
    params = fe.get("parameters") or {}
    rec = _record(name, ver)
    known = _extractor_outputs().get(name or "")
    if rec is None and not known and name != "passthrough_extractor":
        return None
    carried = _carried(fe, source, name, rec)
    if _stores_only(name, rec):
        for n, f in stored_file_fields(carried).items():
            carried.setdefault(n, {k: v for k, v in carried[f].items() if k != "required"} if isinstance(carried[f], dict) else carried[f])
    own: dict = {}
    if known:
        own.update(known.get("output_properties") or {})
    if rec is not None:
        names = by_type()
        for k, t in (rec.get("writes") or {}).items():
            if t != "vector":
                own[names.get(t, k)] = {"type": t}
        if rec.get("pieces"):
            own.update({"start_time": {"type": "number"}, "end_time": {"type": "number"}, "chunk_index": {"type": "integer"}})
        ws = rec.get("writes_schema")
        extra = {}
        if _asks_a_model(rec):
            extra.update(_schema_fields(params.get("output_schema")))
        if isinstance(ws, str) and ws:
            extra.update(_schema_fields(params.get(ws) if params.get(ws) is not None else (rec.get("parameters") or {}).get(ws)))
        extra.update(piece_file_fields(rec, fe.get("input_mappings") or {}, source))
        own = {**extra, **own}
    return {**carried, **own}


def collection_properties(c: dict, source: dict) -> dict | None:
    """The fields collection c, over a source with these fields, declares, or None when minipeek cannot say."""
    transform = c.get("retriever_transform")
    if not isinstance(transform, dict):
        return output_properties(c.get("feature_extractor") or {}, source)
    written = [w for w in transform.get("write_back_fields") or [] if isinstance(w, dict) and w.get("target_field")]
    return {w["target_field"]: {"type": w.get("type") or "string"} for w in written} or dict(source)


def mapping_error(fe: dict, source: dict | None, source_type: str) -> str | None:
    """Mixpeek's refusal of input_mappings that name a field the source does not declare, or None."""
    mappings = fe.get("input_mappings")
    if not isinstance(mappings, dict) or not mappings or not source:
        return None
    missing = []
    for key, mapped in mappings.items():
        for path in mapped if isinstance(mapped, list) else [mapped]:
            if not isinstance(path, str):
                continue
            if path.removeprefix("payload.").split(".", 1)[0] not in source:
                missing.append(f"'{key}' → '{path}'")
    if not missing:
        return None
    avail = list(source)[:10]
    more = f", ... ({len(source) - 10} more)" if len(source) > 10 else ""
    return (f"Input mapping field(s) not found in {source_type} schema: {', '.join(missing)}. "
            f"Available fields in {source_type} schema: {', '.join(repr(f) for f in avail)}{more}. "
            "\n\nThis configuration would cause the extractor to silently produce no documents at runtime because the "
            "required input fields don't exist.")
