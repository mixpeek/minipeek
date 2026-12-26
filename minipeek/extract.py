"""Feature extractors: a collection's feature_extractor run over its source rows, in process.

Supported, with Mixpeek's names and parameters:

- text_extractor@v1       text -> one document, a text vector (the default text output: contract/local.json, outputs)
- image_extractor@v1      image -> one document (a video: one per distinct frame, with its times), an image vector (the default image output)
- multimodal_extractor@v1 video (or image, text) -> one document per segment. split_method time (time_split_interval,
                          default 10 s), scene (scene_detection_threshold), whole, or windows (split_windows).
    Mixpeek's video embedding reads the whole segment; minipeek's stand-in embeds its middle frame, or with
    embedding_frames N, the mean of up to N frames spread across the segment (one a second).
                          run_multimodal_embedding embeds each segment's middle frame; run_video_description with
                          description_prompt (and response_shape) asks a model about the segment.
- passthrough_extractor@v1 one document per row, its fields only; a file it stores is also written under the name
                          for its type (video_segment_url, thumbnail_url, audio_url) where its schema declares it

A source is a bucket (rows are objects) or another collection (rows are its documents, so layers chain: scenes of
an ad, then hooks of a scene). Every document keeps lineage to the object it came from.

An extractor or parameter minipeek can't run raises ExtractError naming it. The batch records it; nothing is
skipped quietly. A row with nothing at its mapped input fails the same way (MappedInputMissing, naming the
collection, the mapped field and the source) and no document is written for it.
"""

from __future__ import annotations

from . import defaults

import contextlib
import contextvars
import io

import os
import re
from pathlib import Path
import time
from typing import Any

from . import embed, llm, media, plugins
from .filters import get
from .store import Namespace, new_id

# Every document field an extractor writes a blob reference to. /ui/media serves a ref only when a document names it
# in one of these, so a field written here and missing from this list answers 404 (a video's frame in thumbnail_url did).
MEDIA_FIELDS = ("video_segment_url", "source_video_url", "video_url", "image_url", "thumbnail_url", "face_crop_url",
                "audio_url")

DEFAULT_OUTPUT = {
    "text_extractor": defaults.get("outputs.text"),
    "image_extractor": defaults.get("outputs.image"),
    "multimodal_extractor": defaults.get("outputs.multimodal"),
    "document_graph_extractor": defaults.get("outputs.document_graph"),  # Mixpeek's vector index name
}
# Mixpeek's multimodal_extractor v2 embeds with a hosted model and names its vector after it; a local model stands in here
DEFAULT_OUTPUT_BY_VERSION = {("multimodal_extractor", "v2"): defaults.get("outputs.multimodal_v2")}


def default_output(name: str, version: str = "v1") -> str | None:
    """The output a short URI (mixpeek://<extractor>@<version>) or an extractor with no model parameter resolves to:
    the version's own, a declared plugin's single vector, else the extractor's default. None when there isn't one."""
    if (name, version) in DEFAULT_OUTPUT_BY_VERSION:
        return DEFAULT_OUTPUT_BY_VERSION[(name, version)]
    plug = plugins.resolve(name, version)
    if plug and plug.get("kind") == "huggingface":
        return plug["model"]  # its vectors are kept by model (embed.parse_uri)
    if plug and plug.get("kind") == "python":
        return plug["vectors"][0] if len(plug["vectors"]) == 1 else None
    if plug:
        return plug.get("model") or DEFAULT_OUTPUT.get(plug["base"])
    return DEFAULT_OUTPUT.get(name)


TRANSCRIPTION_OUTPUT = defaults.get("outputs.text")  # Mixpeek's multimodal_extractor_v1_transcription_embedding
SPLIT_BY = ("none", "characters", "words", "sentences", "paragraphs", "pages")
SUPPORTED = ("text_extractor", "image_extractor", "multimodal_extractor", "passthrough_extractor", "face_identity_extractor",
             "document_graph_extractor",
             "audio_fingerprint_extractor", "video_compose")


class ExtractError(ValueError):
    pass


def feature_uris(fe: dict) -> list[str]:
    name, ver = fe.get("feature_extractor_name"), fe.get("version", "v1")
    p = fe.get("parameters") or {}
    plug = plugins.resolve(name, ver)
    if plug and plug["kind"] == "python":
        return [f"mixpeek://{name}@{ver}/{out}" for out in plug["vectors"]]
    if plug and plug["kind"] == "huggingface":
        return [f"mixpeek://{name}@{ver}/{plug['output']}"]
    if plug:
        base = DEFAULT_OUTPUT.get(plug["base"])
        out = plug.get("model") or base
        return [f"mixpeek://{name}@{ver}/{out}"] if out else []
    if name == "passthrough_extractor":
        return []
    if name == "video_compose":  # composes files; no vector
        return []
    if name == "audio_fingerprint_extractor":
        from .audio import output_name

        return [f"mixpeek://{name}@{ver}/{output_name(p.get('model'))}"]
    if name == "face_identity_extractor":
        from .faces import output

        return [f"mixpeek://{name}@{ver}/{output(p)}"]
    if name == "multimodal_extractor":  # the visual vector, and the spoken words' text vector when asked for
        out = [] if p.get("run_multimodal_embedding") is False else [p.get("model") or p.get("embedding_model") or default_output(name, ver)]
        if p.get("run_transcription_embedding"):
            out.append(TRANSCRIPTION_OUTPUT)
        return [f"mixpeek://{name}@{ver}/{o}" for o in out]
    out = p.get("model") or p.get("embedding_model") or DEFAULT_OUTPUT.get(name)
    return [f"mixpeek://{name}@{ver}/{out}"] if out else []


def _base(row: dict, coll: dict, from_collection: bool) -> dict:
    lin = (row.get("_internal") or {}).get("lineage") or {}
    root = row.get("root_object_id") or lin.get("root_object_id") or row.get("object_id")
    d: dict[str, Any] = {"document_id": new_id("documents"), "collection_id": coll["collection_id"],
                         "root_object_id": root, "source_object_id": row.get("object_id") or row.get("source_object_id")}
    lineage = {"root_object_id": root, "source_object_id": d["source_object_id"]}
    # every document knows its level (its collection) and every ancestor's document by level, so a hit at any depth
    # rolls up to any ancestor with a group_by on ancestors.<level> (or root_object_id for the object it came from)
    d["level"] = coll.get("collection_name")
    if from_collection:
        d["source_document_id"] = row.get("document_id")
        lineage.update({"source_document_id": row.get("document_id"), "source_collection_id": row.get("collection_id")})
        anc = {**(row.get("ancestors") or {}), **({row["level"]: row.get("document_id")} if row.get("level") else {})}
        if anc:
            d["ancestors"] = anc
        d["depth"] = len(anc) + 1
    else:
        d["depth"] = 1
    d["_internal"] = {"lineage": lineage, "created_at": time.time()}
    if row.get("edges"):  # a document carries its source's edges at its root, as Mixpeek's documents do
        d["edges"] = list(row["edges"])
    fe = coll.get("feature_extractor") or {}
    for fp in fe.get("field_passthrough") or []:
        path = fp.get("source_path") if isinstance(fp, dict) else fp
        target = (fp.get("target_path") if isinstance(fp, dict) else None) or path
        v = get(row, path)
        if v is not None:
            d[target] = v
    return d


def _input(row: dict, fe: dict, name: str) -> Any:
    m = (fe.get("input_mappings") or {}).get(name)
    if m is None:
        return None
    if isinstance(m, dict):
        m = m.get("path") or m.get("source_path") or m.get("field")
    return get(row, m)


def _jpeg(img, max_side: int, quality: int = 85) -> bytes:
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side))
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=quality)
    return b.getvalue()


def tile_grid(data: bytes, grid: dict) -> list[tuple[int, bytes]]:
    """Cloud's tile_grid {cols 3, rows 2 (each 1 to 4), include_full_frame true}: tile 0 is the full frame (re-encoded
    at 640 px when larger), then cols x rows non-overlapping crops row by row, JPEG q85 at most 448 px a side.
    -> [(tile_index, bytes)]."""
    from PIL import Image

    g = grid if isinstance(grid, dict) else {}
    cols, rows = int(g.get("cols", 3)), int(g.get("rows", 2))
    if not (1 <= cols <= 4 and 1 <= rows <= 4):
        raise ExtractError("tile_grid cols and rows are each 1 to 4")
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    out = [(0, data if max(w, h) <= 640 else _jpeg(img, 640))] if g.get("include_full_frame", True) else []
    for r in range(rows):
        for c in range(cols):
            box = (c * w // cols, r * h // rows, (c + 1) * w // cols, (r + 1) * h // rows)
            out.append((r * cols + c + 1, _jpeg(img.crop(box), 448)))
    return out


def region_crops(data: bytes, spec: dict) -> list[tuple[str, dict, bytes]]:
    """A grid of crops for small things in a big image (logos): grid n (3) at steps of W/(n+1), each crop `size`
    (0.5) of the side, saved as JPEG at `quality` (90) before embedding, as a customer's evaluation built them
    (12-10). -> [(label "gx,gy", box as fractions {x1, y1, x2, y2}, bytes)]."""
    from PIL import Image

    spec = spec if isinstance(spec, dict) else {}
    n, size, q = int(spec.get("grid", 3)), float(spec.get("size", 0.5)), int(spec.get("quality", 90))
    im = Image.open(io.BytesIO(data)).convert("RGB")
    W, H = im.size
    out = []
    for gx in range(n):
        for gy in range(n):
            x0, y0 = int(gx * W / (n + 1)), int(gy * H / (n + 1))
            x1, y1 = x0 + int(W * size), y0 + int(H * size)
            b = io.BytesIO()
            im.crop((x0, y0, x1, y1)).save(b, "JPEG", quality=q)
            out.append((f"{gx},{gy}", {"x1": x0 / W, "y1": y0 / H, "x2": min(x1, W) / W, "y2": min(y1, H) / H}, b.getvalue()))
    return out


def _html_article(ref: Any, p: dict) -> tuple[dict | None, str | None]:
    """source_type html, as Mixpeek's text_extractor does it: the field holds a page's markup, inline or a file
    (path, https URL, file:// or data: URI). Returns ({"text", "meta"}, None) or (None, why).

    The article body is embedded, not the field's value: before this the path or URL itself was embedded as the
    document's text with no word. Needs trafilatura (pip install 'minipeek[html]'), as Mixpeek uses.
    """
    try:
        import trafilatura
    except ImportError:
        return None, "source_type html needs trafilatura: pip install 'minipeek[html]'"
    raw = str(ref)
    if not raw.lstrip().startswith("<"):
        try:
            raw = media.read_bytes(raw).decode("utf-8", errors="replace")
        except (OSError, ValueError) as e:
            return None, f"source_type html could not read the page at the mapped input: {e}"
    body = trafilatura.extract(raw, include_comments=False, include_tables=True)
    extraction = "article"
    if not body and p.get("html_allow_page_text"):
        body = trafilatura.html2txt(raw)
        extraction = "page_text"
    if not body:
        return None, "no article body found"
    md = trafilatura.extract_metadata(raw)
    meta = {"extraction": extraction}
    if md is not None:
        for key, attr in (("title", "title"), ("author", "author"), ("published_on", "date"),
                          ("site_name", "sitename"), ("description", "description"), ("canonical_url", "url")):
            if getattr(md, attr, None):
                meta[key] = getattr(md, attr)
    import re as _re
    lang = _re.search(r"<html[^>]*\blang=[\"']([^\"']+)", raw, _re.I)
    if lang:
        meta["language"] = lang.group(1)
    return {"text": body, "meta": meta}, None


def _is_pdf(ref: Any) -> bool:
    """A blob reference that holds a PDF: by its name, else by its first bytes."""
    if not isinstance(ref, str) or not ref:
        return False
    if ref.split("?")[0].lower().endswith(".pdf") or ref.startswith("data:application/pdf"):
        return True
    try:
        with open(media.local_path(ref), "rb") as f:
            return f.read(5) == b"%PDF-"
    except (OSError, ValueError):
        return False


def _is_video(ref: Any) -> bool:
    if not isinstance(ref, str) or not ref:
        return False
    try:
        return media.is_video(media.local_path(ref))
    except (OSError, ValueError):
        return False


def pdf_pages(ref: str, dpi: int = 100) -> list[tuple[int, bytes]]:
    """Each page of a PDF rendered to PNG with poppler's pdftoppm: [(page_number from 1, png bytes)]."""
    import subprocess
    import tempfile

    src = media.local_path(ref)
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run(["pdftoppm", "-r", str(dpi), "-png", str(src), f"{tmp}/page"], capture_output=True,
                           text=True, timeout=600)
        if p.returncode != 0:
            raise ExtractError(f"pdftoppm could not read {ref}: {p.stderr.strip()[:300]}")
        files = sorted(Path(tmp).glob("page-*.png"), key=lambda f: int(f.stem.rsplit("-", 1)[1]))
        return [(int(f.stem.rsplit("-", 1)[1]), f.read_bytes()) for f in files]


def pdf_blocks(ref: str, min_text_length: int = 20) -> list[dict]:
    """document_graph_extractor's rows, one per text block: page_number (from 1), block_index (from 0 on
    its page), object_type, bbox, text_raw, total_pages, source_file. PyMuPDF's blocks with their boxes when it is
    installed (Mixpeek's default layout_detector), else poppler's text split into paragraphs, with no box."""
    src = media.local_path(ref)
    out: list[dict] = []
    try:
        import fitz  # PyMuPDF
    except ImportError:
        fitz = None
    if fitz is not None:
        with fitz.open(str(src)) as doc:
            total = doc.page_count
            for pno, page in enumerate(doc, start=1):
                i = 0
                for x0, y0, x1, y1, text, _n, kind in page.get_text("blocks"):
                    text = " ".join(str(text).split())
                    if kind != 0 or len(text) < min_text_length:
                        continue
                    out.append({"page_number": pno, "block_index": i, "object_type": "text",
                                "bbox": {"x0": x0, "y0": y0, "x1": x1, "y1": y1}, "text_raw": text,
                                "total_pages": total, "source_file": Path(str(ref).split("?")[0]).name})
                    i += 1
        return out
    pages = media.pdf_text(str(src)).split("\f")
    for pno, page in enumerate(pages, start=1):
        i = 0
        for para in re.split(r"\n\s*\n", page):
            text = " ".join(para.split())
            if len(text) < min_text_length:
                continue
            out.append({"page_number": pno, "block_index": i, "object_type": "text", "bbox": None,
                        "text_raw": text, "total_pages": len(pages), "source_file": Path(str(ref).split("?")[0]).name})
            i += 1
    return out


def _warn(d: dict, msg: str) -> None:
    d["_internal"].setdefault("warnings", []).append(msg)


def _segments(path: str, p: dict, dur: float) -> list[tuple[float, float, str | None]]:
    method = p.get("split_method", "time")
    if method == "whole":
        return [(0.0, dur, None)]
    if method == "time":
        step = float(p.get("time_split_interval") or 10)
        out, t = [], 0.0
        while t < dur - 1e-6:
            out.append((round(t, 3), round(min(t + step, dur), 3), None))
            t += step
        return out
    if method == "scene":
        cuts = [0.0] + [c for c in media.scene_cuts(path, float(p.get("scene_detection_threshold") or 0.3)) if 0 < c < dur] + [dur]
        return [(a, b, None) for a, b in zip(cuts, cuts[1:]) if b - a > 0.05]
    if method == "windows":
        out = []
        for w in p.get("split_windows") or []:
            a, b = float(w["start"]), float(w.get("end") if w.get("end") is not None else dur)
            if a < dur:
                out.append((a, min(b, dur), w.get("name")))
        return out
    raise ExtractError(f"split_method {method!r} is not supported here (use time, scene, whole or windows)")


def split_text(text: str, p: dict) -> list[str]:
    """text_extractor's split_by, chunk_size and chunk_overlap, counted in the strategy's own unit (as Mixpeek does)."""
    by = str(p.get("split_by") or "none")
    by = {"character": "characters", "word": "words", "sentence": "sentences", "paragraph": "paragraphs", "page": "pages"}.get(by, by)
    if by == "none":
        return [text]
    if by not in SPLIT_BY:
        raise ExtractError(f"split_by {by!r} is not supported here (use {', '.join(SPLIT_BY)})")
    size = max(1, int(p.get("chunk_size") or 1000))
    overlap = max(0, min(int(p.get("chunk_overlap") or 0), size - 1))
    if by == "characters":
        units, sep = list(text), ""
    elif by == "words":
        units, sep = text.split(), " "
    elif by == "sentences":
        units, sep = [x for x in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if x], " "
    elif by == "paragraphs":
        units, sep = [" ".join(x.split()) for x in re.split(r"\n\s*\n", text) if x.strip()], "\n\n"
    else:  # pages: pdftotext's form feeds
        units, sep = [" ".join(x.split()) for x in text.split("\f")], "\n\n"
    out, i = [], 0
    while i < len(units):
        chunk = sep.join(units[i:i + size]).strip()
        if chunk:
            out.append(chunk)
        i += size - overlap
    return out or [text]


def _resolve(coll: dict) -> tuple[dict | None, dict, str | None]:
    """(plugin, feature_extractor, name) a collection runs: a declarative plugin runs the built-in it extends, with
    its input field and model; a Python plugin keeps its own."""
    fe = coll.get("feature_extractor") or {"feature_extractor_name": "passthrough_extractor"}
    name = fe.get("feature_extractor_name")
    plug = plugins.resolve(name, fe.get("version", "v1"))
    if plug and plug["kind"] != "python":
        uri_out = embed.parse_uri(feature_uris(fe)[0])[2] if feature_uris(fe) else None
        fe = {**fe, "feature_extractor_name": plug["base"], "version": plug["base_version"],
              "parameters": {**(fe.get("parameters") or {}), **({"model": uri_out} if uri_out else {})}}
        if plug.get("input_field") and not fe.get("input_mappings"):
            key = {"text_extractor": "text", "image_extractor": "image"}.get(plug["base"], "video")
            fe["input_mappings"] = {key: plug["input_field"]}
        name = plug["base"]
    return plug, fe, name


# The inputs each built-in reads: a row with a value at any one of them has an input.
_READS = {"text_extractor": ("text",), "image_extractor": ("image", "text"), "document_graph_extractor": ("pdf",),
          "audio_fingerprint_extractor": ("audio", "video"), "face_identity_extractor": ("image", "video"),
          "multimodal_extractor": ("video", "image", "text")}
# The built-ins that read a piece's span of its source video when the piece has no clip of its own.
_READS_SPAN = ("audio_fingerprint_extractor", "face_identity_extractor", "multimodal_extractor")


class MappedInputMissing(ExtractError):
    """A row with nothing at any input its collection maps. The row fails by name: an empty document in its place
    would make an index look built when it holds nothing."""


def _source_label(ns: Namespace | None, coll: dict) -> str:
    src = coll.get("source") or {}
    kind = "collection" if src.get("type") == "collection" else "bucket"
    names = []
    for i in src.get(f"{kind}_ids") or []:
        rec = ns.find(f"{kind}s", i) if ns is not None else None
        names.append((rec or {}).get(f"{kind}_name") or i)
    return f"{kind} {', '.join(repr(n) for n in names)}" if names else kind


def missing_input(ns: Namespace | None, coll: dict, row: dict, from_collection: bool, seen: dict | None = None) -> str | None:
    """Why a row cannot be extracted for lack of input, or None when it is to be extracted as it is.

    A row has an input when any input the extractor reads holds a value at its mapped field, or the row is a piece
    with a span of its source video and the extractor reads spans. A row without one fails, unless every field the
    collection maps is one the bucket's schema leaves optional (declared.optional_field): an object may leave such a
    field out, and that row keeps its document with a warning. A field a collection above declares it writes is
    never optional: one that holds nothing there was promised and not filled.

    A collection that only stores fields, and one a function runs, read no mapped input here (a function refuses a
    missing mapped file itself). `seen` keeps the answer per mapped field across the rows of one run."""
    plug, fe, name = _resolve(coll)
    reads = _READS.get(name or "")
    if (plug and plug["kind"] == "python") or not reads:
        return None
    if any(_input(row, fe, k) for k in reads):
        return None
    if from_collection and name in _READS_SPAN and row.get("source_video_url") and (
            row.get("start_time") is not None or name == "multimodal_extractor"):
        return None
    if from_collection and name == "multimodal_extractor" and row.get("video_segment_url"):
        return None
    mapped = {k: m for k in reads for m in [_mapped_field(fe, k)] if m}
    if mapped and ns is not None:
        from . import declared

        seen = seen if seen is not None else {}
        for m in mapped.values():
            if m not in seen:
                seen[m] = declared.optional_field(ns, coll.get("source") or {}, m.removeprefix("payload.").split(".", 1)[0])
        if all(seen[m] for m in mapped.values()):
            return None
    what = (f"nothing at the mapped input {', '.join(f'{k} → {m!r}' for k, m in mapped.items())}" if mapped
            else f"no input mapped (it reads {' or '.join(reads)})")
    rid = row.get("document_id" if from_collection else "object_id")
    return (f"collection {coll.get('collection_name')!r}: {what} on {'document' if from_collection else 'object'} "
            f"{rid} of {_source_label(ns, coll)}; no document was written for it")


def _mapped_field(fe: dict, key: str) -> str | None:
    m = (fe.get("input_mappings") or {}).get(key)
    if isinstance(m, dict):
        m = m.get("path") or m.get("source_path") or m.get("field")
    return m if isinstance(m, str) and m else None


def _absent(ns, coll: dict, row: dict, from_collection: bool, unreadable: str = "") -> None:
    """Fail a row that has no input (missing_input); return for one whose mapped field is optional, which the caller
    writes as a document with a warning. `unreadable` fails a row whose field holds a value that is not the input."""
    msg = missing_input(ns, coll, row, from_collection)
    if msg is None and unreadable and any(_input(row, _resolve(coll)[1], k) for k in _READS.get(_resolve(coll)[2] or "", ())):
        rid = row.get("document_id" if from_collection else "object_id")
        msg = (f"collection {coll.get('collection_name')!r}: {unreadable} on {'document' if from_collection else 'object'} "
               f"{rid} of {_source_label(ns, coll)}; no document was written for it")
    if msg is not None:
        raise MappedInputMissing(msg)


# A batch's per-row progress hook, set around extract.run with counting() so run keeps its signature (tests and
# callers replace run with a four-argument function).
ON_ROW: contextvars.ContextVar = contextvars.ContextVar("minipeek_on_row", default=None)


@contextlib.contextmanager
def counting(on_row):
    token = ON_ROW.set(on_row)
    try:
        yield
    finally:
        ON_ROW.reset(token)


def _counted(rows: list[dict], on_row):
    """The rows, calling on_row after the loop body has finished with each one."""
    for row in rows:
        yield row
        if on_row is not None:
            on_row()


def run(ns: Namespace, coll: dict, rows: list[dict], from_collection: bool) -> list[dict]:
    """Documents for these source rows. Inside `counting(on_row)`, on_row is called once as each row finishes (a
    batch's live progress reads it)."""
    plug, fe, name = _resolve(coll)
    if plug and plug["kind"] == "python":
        return _python_plugin(plug, fe, coll, rows, from_collection, ns.list("collections") if plug.get("card") else None)
    if name not in SUPPORTED:
        raise ExtractError(f"extractor {name!r} has no local implementation; minipeek runs {', '.join(SUPPORTED)}")
    p = fe.get("parameters") or {}
    uris = feature_uris(fe)
    if name == "multimodal_extractor":  # the visual vector's; the transcription's is made beside it
        uris = uris if p.get("run_multimodal_embedding") is not False else []
    out_name = embed.parse_uri(uris[0])[2] if uris else None
    emb = embed.embedder(out_name) if out_name else None
    html = name == "text_extractor" and p.get("source_type") == "html"
    if emb is not None and name in ("text_extractor", "image_extractor") and not html:  # one batch, then cache hits
        vals = [v for v in (_input(r, fe, "text" if name == "text_extractor" else "image") for r in rows)
                if v and not (name == "image_extractor" and (_is_pdf(v) or _is_video(v)))]  # pages, frames: below
        if vals and name == "text_extractor":
            emb.text([c for v in vals for c in split_text(str(v), p)])
        elif vals:
            emb.image([media.read_bytes(v) for v in vals])
    fill: dict = {}
    if name == "passthrough_extractor" and ns is not None:
        # A collection that only stores fields declares each file it stores under the name for its type
        # (declared.py); its documents carry what it declares, so a collection reading one finds the file there.
        from . import declared

        fill = declared.stored_file_fill(coll.get("feature_extractor") or {"feature_extractor_name": name},
                                         declared.source_fields(ns, coll.get("source") or {}))
    docs: list[dict] = []
    for row in _counted(rows, ON_ROW.get()):
        if name == "passthrough_extractor":
            d = _base(row, coll, from_collection)
            for k, v in row.items():
                if not k.startswith("_") and k not in d and k not in ("object_id", "bucket_id", "blobs", "document_id",
                                                                   "collection_id", "status", "last_batch_id",
                                                                   "updated_at", "lifecycle_state"):
                    d.setdefault(k, v)
            for conventional, held in fill.items():
                if d.get(conventional) in (None, "") and d.get(held) not in (None, ""):
                    d[conventional] = d[held]
            docs.append(d)
        elif name == "text_extractor":
            text = _input(row, fe, "text")
            if not text:
                _absent(ns, coll, row, from_collection)
            article, why = (_html_article(text, p) if html and text else (None, None))
            if html:
                text = article["text"] if article else None
            chunks = split_text(str(text), p) if text else [None]
            for i, chunk in enumerate(chunks):
                d = _base(row, coll, from_collection)
                if article:
                    d["html_article"] = article["meta"]
                if why:
                    _warn(d, why)
                d["text"] = chunk
                if len(chunks) > 1 or (p.get("split_by") or "none") != "none":
                    d["chunk_index"] = i
                if chunk:
                    d["_vectors"] = {out_name: emb.text([chunk])[0].tolist()}
                    d["_internal"]["embedder"] = emb.name
                else:
                    _warn(d, "no text at the mapped input")
                docs.append(d)
        elif name == "image_extractor" and p.get("tile_grid") and _input(row, fe, "image"):
            # Cloud's tile_grid (image_extractor/v1/processors/tiling.py): tile 0 the full frame, then cols x rows crops
            ref = _input(row, fe, "image")
            parts = tile_grid(media.read_bytes(ref), p["tile_grid"])
            vecs = emb.image([b for _, b in parts])
            key = f"{row.get('object_id') or row.get('root_object_id')}:0"
            for (i, _), v in zip(parts, vecs):
                d = _base(row, coll, from_collection)
                d.update({"image_url": ref, "tile_index": i, "frame_key": key})
                d["_vectors"] = {out_name: v.tolist()}
                d["_internal"]["embedder"] = emb.name
                docs.append(d)
        elif name == "image_extractor" and p.get("regions") and _input(row, fe, "image"):
            # regions: a grid of crops, one document each (and the whole image unless include_whole is false)
            ref = _input(row, fe, "image")
            data = media.read_bytes(ref)
            parts = ([("whole", None, data)] if (p["regions"] or {}).get("include_whole", True) else []) + \
                region_crops(data, p["regions"])
            vecs = emb.image([b for _, _, b in parts])
            for (label, box, _), v in zip(parts, vecs):
                d = _base(row, coll, from_collection)
                d.update({"image_url": ref, "region": label, **({"region_box": box} if box else {})})
                d["_vectors"] = {out_name: v.tolist()}
                d["_internal"]["embedder"] = emb.name
                docs.append(d)
        elif name == "image_extractor" and _is_pdf(_input(row, fe, "image")):
            # A PDF as an image: one document per page, as Mixpeek's image_extractor reads a PDF
            ref = _input(row, fe, "image")
            pages = pdf_pages(ref, int(p.get("render_dpi") or 100))
            vecs = emb.image([b for _, b in pages]) if pages else []
            for (num, _), v in zip(pages, vecs):
                d = _base(row, coll, from_collection)
                d.update({"image_url": ref, "page_number": num, "total_pages": len(pages)})
                d["_vectors"] = {out_name: v.tolist()}
                d["_internal"]["embedder"] = emb.name
                docs.append(d)
            if not pages:
                d = _base(row, coll, from_collection)
                _warn(d, "the PDF at the mapped input has no pages")
                docs.append(d)
        elif name == "image_extractor" and _is_video(_input(row, fe, "image")):
            # A video as an image: one document per visually distinct frame, as Mixpeek's image_extractor reads one
            ref = _input(row, fe, "image")
            offset = float(row.get("start_time") or 0.0) if from_collection else 0.0
            frames = media.distinct_frames(str(media.local_path(ref)))
            for i, ((start, end, jpeg), v) in enumerate(zip(frames, emb.image([f for _, _, f in frames]))):
                d = _base(row, coll, from_collection)
                d.update({"chunk_index": i, "start_time": offset + start, "end_time": offset + end,
                          "thumbnail_url": str(media.keep_bytes(jpeg, ".jpg"))})
                d["_vectors"] = {out_name: v.tolist()}
                d["_internal"]["embedder"] = emb.name
                docs.append(d)
        elif name == "document_graph_extractor":
            ref = _input(row, fe, "pdf")
            blocks = pdf_blocks(ref, int(p.get("min_text_length") or 20)) if ref else []
            embed_text = p.get("run_text_embedding") is not False and emb is not None
            for blk in blocks:
                d = _base(row, coll, from_collection)
                d.update(blk)
                d["text"] = blk["text_raw"]
                if embed_text:
                    d["_vectors"] = {out_name: emb.text([blk["text_raw"]])[0].tolist()}
                    d["_internal"]["embedder"] = emb.name
                docs.append(d)
            if not ref:
                _absent(ns, coll, row, from_collection)
            if not blocks:
                d = _base(row, coll, from_collection)
                _warn(d, "no PDF at the mapped input" if not ref else "the PDF has no text blocks")
                docs.append(d)
        elif name == "image_extractor":
            ref = _input(row, fe, "image")
            if not ref and not _input(row, fe, "text"):
                _absent(ns, coll, row, from_collection)
            d = _base(row, coll, from_collection)
            if ref:
                d["image_url"] = ref
                d["_vectors"] = {out_name: emb.image([media.read_bytes(ref)])[0].tolist()}
                d["_internal"]["embedder"] = emb.name
            elif _input(row, fe, "text"):
                # words in the picture index's own space (its text side): a label row a picture can be joined to
                d["_vectors"] = {out_name: emb.text([str(_input(row, fe, "text"))], role="query")[0].tolist()}
                d["_internal"]["embedder"] = emb.name
            else:
                _warn(d, "no image at the mapped input")
            docs.append(d)
        elif name == "audio_fingerprint_extractor":  # one document per audio segment, as Mixpeek's (audio.py)
            from . import audio as ax

            ref = _input(row, fe, "audio") or _input(row, fe, "video")
            lo, hi = 0.0, None
            if not ref:
                span = _video_span(row, fe, from_collection)  # a piece with no clip: its span of the source video
                if span is not None:
                    ref, lo, hi = span
            if not ref:
                _absent(ns, coll, row, from_collection)
                d = _base(row, coll, from_collection)
                _warn(d, "no audio at the mapped input")
                docs.append(d)
                continue
            src = "audio" if _input(row, fe, "audio") else "video"
            for sgm in ax.segments(str(media.local_path(ref)), p, src, lo, hi):
                d = _base(row, coll, from_collection)
                d.update({k: v for k, v in sgm.items() if not k.startswith("_")})
                d["audio_url"] = ref
                d["_vectors"] = {ax.output_name(p.get("model")): sgm["_vector"].tolist()}
                d["_internal"]["embedder"] = sgm["embedding_model"]
                docs.append(d)
        elif name == "face_identity_extractor":  # one document per face, as Mixpeek's (faces.py)
            from . import faces as fx

            ref = _input(row, fe, "image")
            span = None if ref else _video_span(row, fe, from_collection)
            if span is not None:  # a video, or a piece's span of one: faces sampled over time, deduplicated (faces.py)
                for f in fx.video_faces(*span, p):
                    d = _base(row, coll, from_collection)
                    d.update({k: v for k, v in f.items() if not k.startswith("_")})
                    d["face_crop_url"] = str(media.keep_bytes(f["_crop"], ".jpg"))
                    d["source_video_url"] = span[0]
                    d["_vectors"] = {fx.output(p): f["_vector"].tolist()}
                    d["_internal"]["embedder"] = fx.embedder_name(p)
                    docs.append(d)
                continue
            if not ref:
                _absent(ns, coll, row, from_collection, "the mapped video input does not hold a video")
                d = _base(row, coll, from_collection)
                _warn(d, "no image or video at the mapped input")
                docs.append(d)
                continue
            for f in fx.faces(media.read_bytes(ref), p):
                d = _base(row, coll, from_collection)
                d.update({k: v for k, v in f.items() if not k.startswith("_")})
                d["image_url"] = ref
                d["_vectors"] = {fx.output(p): f["_vector"].tolist()}
                d["_internal"]["embedder"] = fx.embedder_name(p)
                docs.append(d)
    if name == "multimodal_extractor":
        docs.extend(_multimodal_rows(rows, coll, fe, p, from_collection, out_name, emb, ns))
    if name == "video_compose":  # one composed document per row of pieces (video_compose.py)
        from .video_compose import rows_to_docs

        docs.extend(rows_to_docs(rows, fe, lambda r: _base(r, coll, from_collection)))
    return docs


def _video_span(row: dict, fe: dict, from_collection: bool) -> tuple[str, float, float] | None:
    """The video an extractor reads and the span of it: the mapped video input whole, or, for a piece of another
    collection with no clip of its own, its span of its source video (as the multimodal split reads such a row)."""
    ref = _input(row, fe, "video")
    if ref and media.is_video(media.local_path(ref)):
        path = str(media.local_path(ref))
        return path, 0.0, float(media.video_info(path)["duration"])
    if from_collection and row.get("source_video_url") and row.get("start_time") is not None:
        path = str(media.local_path(row["source_video_url"]))
        return path, float(row["start_time"]), float(row.get("end_time") or media.video_info(path)["duration"])
    return None


class PluginContext:
    """What a Python extractor gets beside the row: helpers to read media and embed, and where to warn."""

    media = media
    embed = embed
    llm = llm

    def __init__(self, coll: dict, collections: list[dict] | None = None):
        self.collection = coll
        self.collections = collections or []  # the namespace's collections: a registry function's source chain


_AGAIN_ALONE = object()   # a row whose function ran out of memory beside the others


def _python_plugin(plug, fe, coll, rows, from_collection, collections=None) -> list[dict]:
    docs = []
    ctx = PluginContext(coll, collections)
    params = fe.get("parameters") or {}
    if plug.get("card") and len(rows) > 1:
        # a registry function runs each row in its own process: rows run side by side, results kept in row order
        from concurrent.futures import ThreadPoolExecutor

        n = max(1, int(os.environ.get("MINIPEEK_FUNCTION_WORKERS") or _workers()))
        # the first row runs alone: a function's first call builds its environment and fetches its weights, and two
        # processes doing that at once race on the same files
        first = plug["fn"](rows[0], params, ctx)

        def beside(r):
            try:
                return plug["fn"](r, params, ctx)
            except Exception as e:  # noqa: BLE001  (only the out-of-memory case is kept; every other error is raised)
                if "out of memory" not in str(e).lower():
                    raise
                return _AGAIN_ALONE

        with ThreadPoolExecutor(n) as pool:
            outs = [first] + list(pool.map(beside, rows[1:]))
        # rows side by side share one machine's memory (one GPU's, when the function uses one). A row that ran out of
        # it beside the others runs again by itself, so how many run at once never decides whether a build finishes
        outs = [plug["fn"](rows[k], params, ctx) if o is _AGAIN_ALONE else o for k, o in enumerate(outs)]
    else:
        outs = None
    for k, row in enumerate(rows):
        produced = outs[k] if outs is not None else plug["fn"](row, params, ctx)
        if isinstance(produced, dict):
            produced = [produced]
        for i, item in enumerate(produced or []):
            if not isinstance(item, dict):
                raise ExtractError(f"extractor {fe.get('feature_extractor_name')} returned {type(item).__name__}, "
                                   "not a dict")
            d = _base(row, coll, from_collection)
            internal = d.pop("_internal")
            d.update({k: v for k, v in item.items() if k not in ("document_id", "collection_id")})
            d["_internal"] = {**internal, **(item.get("_internal") or {}), "embedder": f"plugin:{fe.get('feature_extractor_name')}"}
            for name, v in (d.get("_vectors") or {}).items():
                want = plug["vectors"].get(name)
                if want and len(v) != want:
                    raise ExtractError(f"vector {name} has {len(v)} dimensions; the extractor declares {want}")
            docs.append(d)
    return docs


def _workers() -> int:
    return max(1, int(os.environ.get("MINIPEEK_WORKERS") or 4))


def _multimodal_rows(rows, coll, fe, p, from_collection, out_name, emb, ns=None) -> list[dict]:
    """All rows of one batch at once: plan every segment, then read each source video's frames in one pass (videos
    in parallel), embed every frame in one call, and cut a clip file only when a model needs it.

    A row from another collection that is a span of a video (a scene, say) is read from its source video at that
    span: its segments keep the source's clock and nothing is cut or re-encoded to make them."""
    from concurrent.futures import ThreadPoolExecutor

    plans, out_by_row = [], {}
    for idx, row in enumerate(rows):
        video = _input(row, fe, "video")
        window = None
        if not video and from_collection:
            video = row.get("source_video_url") or row.get("video_segment_url")
            if row.get("source_video_url") and row.get("start_time") is not None:
                window = (float(row["start_time"]), float(row.get("end_time") or row["start_time"]))
        if not video:
            if not _input(row, fe, "image") and not _input(row, fe, "text"):
                _absent(ns, coll, row, from_collection)
            out_by_row[idx] = _multimodal_still(row, coll, fe, p, from_collection, out_name, emb)
            continue
        plans.append((idx, row, video, window))

    def probe(plan):
        idx, row, video, window = plan
        path = str(media.local_path(video))
        info = media.video_info(path)
        lo, hi = window or (0.0, info["duration"])
        if p.get("split_windows_field"):
            segs = _field_windows(row, p, lo, hi, idx)
        elif p.get("split_method") == "scene":
            cuts = [c for c in media.scene_cuts_cached(path, float(p.get("scene_detection_threshold") or 0.3)) if lo < c < hi]
            bounds = [lo] + cuts + [hi]
            segs = [(a, b, None) for a, b in zip(bounds, bounds[1:]) if b - a > 0.05]
        else:
            segs = [(a + lo, b + lo, w) for a, b, w in _segments(path, p, hi - lo)]
        return idx, row, video, path, info, segs

    with ThreadPoolExecutor(_workers()) as pool:
        planned = list(pool.map(probe, plans))
        by_path: dict[str, list[float]] = {}
        for _idx, _row, _video, path, _info, segs in planned:
            by_path.setdefault(path, []).extend((a + b) / 2 for a, b, _ in segs)
        frames: dict[tuple[str, float], bytes] = {}
        by_path = {path: ts for path, ts in by_path.items() if media.video_info(path)["width"]}  # audio has no frames
        if True:  # every segment gets its middle frame: the embedding, OCR and the thumbnail a chained tier reads
            def read(item):
                path, times = item
                ts = sorted(set(round(x, 3) for x in times))
                return path, ts, media.frames_at(path, ts)

            for path, ts, fr in pool.map(read, by_path.items()):
                frames.update({(path, x): f for x, f in zip(ts, fr)})
    keys = [(path, round((a + b) / 2, 3)) for _i, _r, _v, path, _inf, segs in planned for a, b, _ in segs]
    seen_keys = [x for x in keys if x in frames]
    vecs = dict(zip(seen_keys, emb.image([frames[x] for x in seen_keys]))) if emb and seen_keys else {}
    pool_n = int(p.get("embedding_frames") or 1)
    if emb and pool_n > 1:
        import numpy as np
  # the segment's vector pooled over frames across it, not its middle frame alone
        for _i, _r, _v, path, _inf, segs in planned:
            if not media.video_info(path)["width"]:
                continue
            for a, b, _ in segs:
                n = max(1, min(pool_n, int(b - a) or 1))
                ts = [a + (b - a) * (i + 0.5) / n for i in range(n)]
                V = emb.image(media.frames_at(path, ts))
                m = np.asarray(V, dtype=np.float32).mean(axis=0)
                vecs[(path, round((a + b) / 2, 3))] = m / (np.linalg.norm(m) or 1.0)
    speech = bool(p.get("run_transcription") or p.get("run_transcription_embedding"))
    said: dict[tuple, str] = {}
    if speech:
        with ThreadPoolExecutor(min(2, _workers())) as pool:  # transcription is heavy: two files at a time at most
            tr = dict(zip({x[3] for x in planned}, pool.map(media.transcript, list({x[3] for x in planned}))))
        said = {(path, a, b): media.words_between(tr[path], a, b) for _i, _r, _v, path, _inf, segs in planned for a, b, _ in segs}
    temb = embed.embedder(TRANSCRIPTION_OUTPUT) if p.get("run_transcription_embedding") else None
    tvecs = {}
    if temb is not None:
        spoken = [t for t in said.values() if t]
        tvecs = dict(zip(spoken, temb.text(spoken))) if spoken else {}
    screen: dict[str, dict] = {}
    if p.get("run_ocr"):
        spans: dict[str, list[tuple[float, float]]] = {}
        for _i, _r, _v, path, info, segs in planned:
            if info["width"]:
                spans.setdefault(path, []).extend((a, b) for a, b, _ in segs)
        screen = {path: _ocr_spans(path, ss) for path, ss in spans.items()}
    needs_clip = bool(p.get("run_video_description") or p.get("response_shape"))
    whole = p.get("split_method", "time") == "whole"
    k = 0
    for idx, row, video, path, info, segs in planned:
        out = []
        for a, b, wname in segs:
            d = _base(row, coll, from_collection)
            # Mixpeek's multimodal_extractor output: duration is the whole video's container duration, frames are
            # time x fps, the aspect ratio is the source's. analysis_fps is the frame rate of the resampled analysis
            # copy Mixpeek samples (2 fps by default); minipeek makes no such copy and reads one frame per segment, so
            # it has no such rate and answers null. Mixpeek probes duration on that copy, whose re-encode can run a
            # few ms past the source (4.017 s for a 4.0 s file); minipeek probes the file it was given.
            fps, w, h = info["fps"], info["width"], info["height"]
            d.update({"start_time": round(a, 3), "end_time": round(b, 3), "duration": round(info["duration"], 6) or None,
                      "start_frame": round(a * fps) if fps else None, "end_frame": round(b * fps) if fps else None,
                      "fps": fps, "source_fps": fps, "analysis_fps": None, "width": w, "height": h,
                      "aspect_ratio": round(w / h, 4) if w and h else None,
                      # the same times in seconds under Mixpeek's _s names; title and transcription_error are null
                      # when the segment has none, as Mixpeek's output schema carries them
                      "start_time_s": round(a, 3), "end_time_s": round(b, 3),
                      "title": d.get("title"), "transcription_error": None,
                      "source_video_url": row.get("source_video_url") or video})
            if wname:
                d["window"] = wname
            seg = media.local_path(video) if whole and not from_collection else None
            if whole and from_collection and row.get("video_segment_url"):
                seg = row["video_segment_url"]  # a whole split of a piece is the piece's own clip
            elem = FIELD_ELEMENTS.pop((id(row), round(a, 3), round(b, 3)), None) if p.get("split_windows_field") else None
            if elem is not None:
                d.update(elem)
                seg = media.cut(path, a, b)  # every piece cut from a document's spans has its own clip, as Mixpeek's segments do
            if needs_clip and seg is None:  # a model reads the clip: cut it now, and only now
                seg = media.cut(path, a, b)
            if seg is not None:
                d["video_segment_url"] = str(seg)
            key = (path, round((a + b) / 2, 3))
            if emb and key in vecs:
                d["_vectors"] = {out_name: vecs[key].tolist()}
                d["_internal"]["embedder"] = emb.name
            elif emb:
                _warn(d, "no picture to embed (audio only)")
            k += 1
            if speech:
                d["transcription"] = said.get((path, a, b), "")
                d["transcription_segments"] = [{"start": round(max(x["start"], a) - a, 3), "end": round(min(x["end"], b) - a, 3), "text": x["text"].strip()}
                                               for x in tr[path] if a <= (x["start"] + x["end"]) / 2 < b and x["text"].strip()]
                if temb is not None and d["transcription"]:
                    d.setdefault("_vectors", {})[TRANSCRIPTION_OUTPUT] = tvecs[d["transcription"]].tolist()
                    d["_internal"].setdefault("embedder", temb.name)
            if key in frames:  # as Mixpeek writes it: a chained image tier maps image: thumbnail_url
                d["thumbnail_url"] = str(media.keep_bytes(frames[key], ".jpg"))
            if p.get("run_ocr") and info["width"]:
                d["ocr_text"], failed, read = screen[path][(a, b)]
                if failed:
                    _warn(d, f"OCR could not read {failed} of {read} frames")
            if needs_clip:
                _describe(d, p, video=seg)
            out.append(d)
        out_by_row[idx] = out
    return [d for i in range(len(rows)) for d in out_by_row.get(i, [])]


FIELD_ELEMENTS: dict[tuple, dict] = {}
MIN_WINDOW_S = 0.5


def _field_windows(row: dict, p: dict, lo: float, hi: float, idx: int) -> list[tuple]:
    """split_windows_field: the windows are the document's own list of {start, end, ...} at that field (a model's
    beats, a transcript's segments), in seconds from the document's own start. Each becomes a segment cut from the
    document's video; the element's other fields go onto it. A window under 0.5 s, or starting past the end, is skipped
    and counted on the document's warnings, as the windows split does."""
    items = get(row, p["split_windows_field"]) or []
    if isinstance(items, str):
        import json as _json

        try:
            items = _json.loads(items)
        except ValueError:
            items = []
    out, skipped = [], 0
    for el in items if isinstance(items, list) else []:
        try:
            a, b = lo + float(el["start"]), min(lo + float(el["end"]), hi)
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        if a >= hi or b - a < MIN_WINDOW_S:
            skipped += 1
            continue
        name = el.get("name") if isinstance(el.get("name"), str) else None
        FIELD_ELEMENTS[(id(row), round(a, 3), round(b, 3))] = {k: v for k, v in el.items() if k not in ("start", "end", "name")}
        out.append((a, b, name))
    if skipped:
        row.setdefault("_window_skips", skipped)
    return out


OCR_FPS, OCR_MAX_FRAMES = 1.0, 60


OCR_READ_AT_ONCE = 1000  # frames held in memory for one read of a video


def _ocr_times(a: float, b: float) -> list[float]:
    """One frame a second across a span, at most OCR_MAX_FRAMES, spread over it."""
    n = max(1, min(OCR_MAX_FRAMES, int((b - a) * OCR_FPS)))
    return [a + (b - a) * (i + 0.5) / n for i in range(n)]


def _ocr_spans(path: str, spans: list[tuple[float, float]]) -> dict[tuple[float, float], tuple[str, int, int]]:
    """The text on screen across each span of one video, as Mixpeek's OCR reads the segment and not one frame: lines
    kept once each in the order they first appear. Each answer is (text, frames OCR could not read, frames read).

    Every span's frames come from one read of the video. A read per span decodes the file from its start each time,
    so a 90 s video in 1 s pieces was decoded 90 times."""
    from concurrent.futures import ThreadPoolExecutor

    def read(jpg):
        try:
            return media.ocr(jpg)
        except ValueError:
            return None

    times = sorted({t for a, b in spans for t in _ocr_times(a, b)})
    texts: dict[float, str | None] = {}
    with ThreadPoolExecutor(_workers()) as pool:
        for i in range(0, len(times), OCR_READ_AT_ONCE):
            ts = times[i:i + OCR_READ_AT_ONCE]
            texts.update(zip(ts, pool.map(read, media.frames_at(path, ts, width=1024))))
    out = {}
    for a, b in spans:
        got = [texts[t] for t in _ocr_times(a, b)]
        lines: dict[str, str] = {}
        for text in got:
            for line in (text or "").splitlines():
                clean = " ".join(line.split())
                if len(clean) >= 2:
                    lines.setdefault(clean.lower(), clean)
        out[(a, b)] = ("\n".join(lines.values()), got.count(None), len(got))
    return out


def _multimodal_still(row, coll, fe, p, from_collection, out_name, emb) -> list[dict]:
    image = _input(row, fe, "image")
    text = _input(row, fe, "text")
    d = _base(row, coll, from_collection)
    if image:
        d["image_url"] = d["thumbnail_url"] = image  # thumbnail_url is the field Mixpeek names
        if emb:
            d["_vectors"] = {out_name: emb.image([media.read_bytes(image)])[0].tolist()}
        if p.get("run_ocr"):
            try:  # one picture OCR can't read leaves its document without text, not the whole batch failed
                d["ocr_text"] = media.ocr(media.read_bytes(image))
            except ValueError as ex:
                _warn(d, f"OCR could not read this picture: {str(ex)[:160]}")
        if p.get("read_exif"):
            d.update(_still_facts(media.read_bytes(image), d))
    elif text:
        d["text"] = text
        if emb:
            d["_vectors"] = {out_name: emb.text([str(text)])[0].tolist()}
    else:
        _warn(d, "no video, image or text at the mapped inputs")
    if emb:
        d["_internal"]["embedder"] = emb.name
    _describe(d, p, images=[media.read_bytes(image)] if image else None, text=text)
    return [d]


#: The fields read_exif writes on a still, each null when the picture does not say.
EXIF_FIELDS = ("taken_at", "latitude", "longitude", "width", "height", "camera")


def _still_facts(raw: bytes, d: dict) -> dict:
    """read_exif: when and where a still was taken and with what, from its EXIF.

    taken_at is DateTimeOriginal (else DateTime) as ISO 8601, with OffsetTimeOriginal when the
    camera wrote one; latitude and longitude are signed decimal degrees from the GPS block; camera
    is Make and Model. width and height are the picture's own pixel size, which every decodable
    picture has, EXIF or not. Anything the picture does not carry is null, so a filter or a sort on
    these fields sees the same keys on every document.
    """
    out: dict[str, Any] = dict.fromkeys(EXIF_FIELDS)
    try:
        from PIL import Image
    except ImportError:
        _warn(d, "read_exif needs Pillow (pip install pillow); EXIF fields left null")
        return out
    try:
        with Image.open(io.BytesIO(raw)) as img:
            out["width"], out["height"] = img.size
            exif = img.getexif()
    except Exception as ex:  # noqa: BLE001 - any undecodable picture keeps its other fields
        _warn(d, f"read_exif could not open this picture: {str(ex)[:160]}")
        return out
    sub = exif.get_ifd(0x8769)  # the Exif IFD holds the original capture time
    when = sub.get(36867) or exif.get(306)
    if isinstance(when, str) and len(when) >= 19 and when[4] == ":" and when[7] == ":":
        iso = when[:10].replace(":", "-") + "T" + when[11:19]
        offset = sub.get(36881)
        out["taken_at"] = iso + offset if isinstance(offset, str) and len(offset) == 6 else iso
    gps = exif.get_ifd(0x8825)
    out["latitude"] = _gps_degrees(gps.get(2), gps.get(1), "S")
    out["longitude"] = _gps_degrees(gps.get(4), gps.get(3), "W")
    camera = " ".join(str(v).strip("\x00 ") for v in (exif.get(271), exif.get(272)) if v)
    out["camera"] = camera or None
    return out


def _gps_degrees(dms, ref, negative: str) -> float | None:
    try:
        deg, mins, secs = (float(v) for v in dms)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    value = deg + mins / 60 + secs / 3600
    return round(-value if str(ref or "").strip().upper() == negative else value, 7)


def _has_children(coll: dict) -> bool:
    return bool(coll.get("_has_children"))


def _describe(d: dict, p: dict, video=None, images=None, text=None) -> None:
    if not (p.get("run_video_description") or p.get("response_shape")):
        return
    prompt = p.get("description_prompt") or "Describe this."
    shape = p.get("response_shape")
    if isinstance(shape, str):
        prompt = prompt + "\n\n" + shape
        shape = None
    try:
        raw, parsed = llm.generate(prompt, video=video, images=images, text=text, schema=shape,
                                   model=p.get("description_model"),
                                   temperature=float((p.get("generation_config") or {}).get("temperature", 0)))
    except llm.LLMUnavailable as e:
        _warn(d, f"description skipped: {e}")
        return
    except Exception as e:  # a failed call is recorded on the document, the batch goes on
        _warn(d, f"description failed: {type(e).__name__}: {str(e)[:300]}")
        return
    if isinstance(parsed, dict):
        for k, v in parsed.items():
            d.setdefault(k, v)
        d["json_output"] = parsed
    else:
        d["description"] = raw
