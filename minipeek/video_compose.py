"""video_compose v1, as Mixpeek's design gives it (research/query-time-creation/DESIGN.md): join ordered pieces of video
into one answer, at three levels with one bill of materials (compose.py).

    playlist   no file: the pieces in order with their offsets in the result
    copy       one file, whole clip files joined without re-encoding (one codec, size and rate)
    reencode   one file at a stated width, height and fps, any mix of sources
    auto       copy when the pieces allow it, else reencode

Two paths, as the design has them:

- batch: a collection's extractor. Each source row names its pieces (input_mappings pieces, default the row's
  `pieces` field: [{source, start, end, id}]) and becomes one document with the composed file at `video_url`, the
  bill of materials at `bill_of_materials`, and duration, level, width and height.
- query time: llm_enrich with feature_uri mixpeek://video_compose@v1/compose. Per candidate it trims that
  candidate's own range; with scope: all it joins the ordered working set into one document (stages_all.py).

Parameters: level (auto), width, height, fps (30). A row that cannot be composed makes
no document, and the batch reports its reason. Mixpeek's director (a chat model that cuts the pieces) is not
available here, and a row that asks for it says so.
"""
from __future__ import annotations

import hashlib
import json

from . import compose as cx

EXTRACTOR = "video_compose"
FEATURE = "compose"
SOURCE_FIELDS = ("video_segment_url", "source_video_url", "video_url", "video", "url")


def run(items: list, params: dict | None = None) -> dict:
    """Compose pieces ({source, start, end, id}); sources may be URLs, paths or data URIs."""
    from . import media

    p = params or {}
    pieces = cx.pieces_from(items)
    shown = {i: x.source for i, x in enumerate(pieces)}
    for i, x in enumerate(pieces):
        try:
            x.source = str(media.local_path(x.source))
        except (FileNotFoundError, OSError) as e:
            raise cx.ComposeError(f"piece {i}: source not found: {shown[i]} ({e})") from None
    level = p.get("level") or "auto"
    out = None
    if level != "playlist":
        key = hashlib.sha256(json.dumps([[x.source, x.start, x.end] for x in pieces] +
                                        [level, p.get("width"), p.get("height"), p.get("fps")]).encode()).hexdigest()[:24]
        out = str(media.cache_dir() / f"compose_{key}.mp4")
    res = cx.compose(pieces, out, level, p.get("width"), p.get("height"), int(p.get("fps") or 30))
    for b in res["pieces"]:  # the bill of materials names each piece as it was asked for
        b["source"] = shown[b["index"]]
    return res


def piece_of(doc: dict, p: dict | None = None) -> dict:
    """A candidate document as a piece: its own clip file, or its time range on its source video."""
    p = p or {}
    fields = [p["piece_source_field"]] if p.get("piece_source_field") else list(SOURCE_FIELDS)
    src = next((doc.get(f) for f in fields if doc.get(f)), None)
    if not src:
        raise cx.ComposeError(f"document {doc.get('document_id')} has no media at {', '.join(fields)}")
    piece = {"source": src, "id": doc.get("document_id")}
    if src == doc.get("source_video_url") and doc.get("start_time") is not None and doc.get("end_time") is not None:
        piece.update(start=float(doc["start_time"]), end=float(doc["end_time"]))
    return piece


def rows_to_docs(rows: list[dict], fe: dict, base) -> list[dict]:
    """The batch path: one composed document per source row."""
    from .extract import ExtractError

    p = fe.get("parameters") or {}
    m = (fe.get("input_mappings") or {}).get("pieces") or "pieces"
    out = []
    for row in rows:
        d = base(row)
        items = row.get(m) if isinstance(m, str) else None
        try:
            if p.get("director"):
                raise cx.ComposeError("the director step is not available in minipeek, so no file was made; run this "
                                      "collection on Mixpeek, or leave director out to join the row's pieces in order")
            res = run(items or [], p)
        except cx.ComposeError as e:  # the row fails with its reason, as on Mixpeek: no document without a video
            raise ExtractError(f"video_compose: {e}") from None
        # the bill of materials has its own field, so the caller's pieces stay at their path (as on Mixpeek)
        d.update({"video_url": res.get("file"), "bill_of_materials": res["pieces"], "duration": res["duration"],
                  "level": res["level"], **({"width": res["width"], "height": res["height"]} if res.get("file") else {})})
        out.append(d)
    return out
