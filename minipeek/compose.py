"""Compose: join ordered pieces of video into one answer, at three levels.

The core of minipeek's `video_compose` extractor, from Mixpeek's prototype (research/query-time-creation/compose.py,
DESIGN.md). A piece is a clip file (a stored segment's own file) or a time range on a source video.

  level 1  playlist   no file: the ordered pieces with their offsets in the result (instant)
  level 2  copy       one file, the clip files joined without re-encoding (pieces must match)
  level 3  reencode   one file at a stated size and rate (any mix of sources)

The bill of materials is the same at every level, so a player, a file and lineage agree.
A bad piece raises. Nothing here returns an empty result to mean "error" (V7).
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from dataclasses import dataclass


class ComposeError(ValueError):
    pass


@dataclass
class Piece:
    source: str                 # path or URL of the media
    start: float | None = None  # None with end None: the whole file (a stored clip)
    end: float | None = None
    id: str = ""                # the document this piece came from (lineage)


def probe(path: str) -> dict:
    if not os.path.exists(path):
        raise ComposeError(f"piece source not found: {path}")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,r_frame_rate,pix_fmt:format=duration", "-of", "json", path],
        capture_output=True, text=True)
    if out.returncode != 0:
        raise ComposeError(f"cannot read {path}: {out.stderr.strip()[:200]}")
    d = json.loads(out.stdout)
    if not d.get("streams"):
        raise ComposeError(f"no video stream in {path}")
    s = d["streams"][0]
    return {"codec": s["codec_name"], "width": s["width"], "height": s["height"],
            "fps": s["r_frame_rate"], "pix_fmt": s.get("pix_fmt"), "duration": float(d["format"]["duration"])}


def plan(pieces: list[Piece]) -> dict:
    """Level 1. The playlist and bill of materials, and which file level the pieces allow."""
    if not pieces:
        raise ComposeError("no pieces to compose")
    bom, t, shapes, whole = [], 0.0, set(), True
    for i, p in enumerate(pieces):
        info = probe(p.source)
        if (p.start is None) != (p.end is None):
            raise ComposeError(f"piece {i}: give both start and end, or neither")
        if p.start is None:
            start, end = 0.0, info["duration"]
        else:
            start, end = float(p.start), float(p.end)
            whole = False
            if not (0 <= start < end):
                raise ComposeError(f"piece {i}: start {start} is not before end {end}")
            if end > info["duration"] + 0.05:
                raise ComposeError(f"piece {i}: end {end} is past the source's {info['duration']:.2f} s")
        dur = end - start
        bom.append({"index": i, "id": p.id, "source": p.source, "start": round(start, 3), "end": round(end, 3),
                    "out_start": round(t, 3), "out_end": round(t + dur, 3)})
        t += dur
        shapes.add((info["codec"], info["width"], info["height"], info["fps"], info["pix_fmt"]))
    return {"duration": round(t, 3), "pieces": bom,
            "file_level": "copy" if (whole and len(shapes) == 1) else "reencode"}


def compose(pieces: list[Piece], out: str | None = None, level: str = "auto",
            width: int | None = None, height: int | None = None, fps: int = 30) -> dict:
    """Levels 2 and 3. level: playlist, copy, reencode or auto (copy when the pieces allow it)."""
    p = plan(pieces)
    if level == "playlist":
        return {**p, "level": "playlist", "file": None}
    if level == "auto":
        level = p["file_level"]
    if level == "copy" and p["file_level"] != "copy":
        raise ComposeError("copy needs whole clip files of one codec, size and rate; use reencode")
    if level not in ("copy", "reencode"):
        raise ComposeError(f"unknown level {level}")
    if not out:
        raise ComposeError("a file level needs an output path")
    if level == "copy":
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            for x in pieces:
                f.write(f"file '{os.path.abspath(x.source)}'\n")
            lst = f.name
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out]
    else:
        first = probe(pieces[0].source)
        w, h = width or first["width"], height or first["height"]
        cmd, filt = ["ffmpeg", "-v", "error", "-y"], []
        for i, b in enumerate(p["pieces"]):
            cmd += ["-ss", str(b["start"]), "-to", str(b["end"]), "-i", b["source"]]
            filt.append(f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps},setsar=1,format=yuv420p[v{i}]")
        filt.append("".join(f"[v{i}]" for i in range(len(pieces))) + f"concat=n={len(pieces)}:v=1:a=0[v]")
        cmd += ["-filter_complex", ";".join(filt), "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out) or os.path.getsize(out) == 0:
        raise ComposeError(f"{level} failed: {r.stderr.strip()[:300]}")
    made = probe(out)
    return {**p, "level": level, "file": out, "file_duration": round(made["duration"], 3),
            "width": made["width"], "height": made["height"]}


def pieces_from(items: list) -> list[Piece]:
    """Pieces from dicts {source, start, end, id} (a piece's source may also be url, file or path)."""
    out = []
    for i, x in enumerate(items or []):
        if not isinstance(x, dict):
            raise ComposeError(f"piece {i} is not an object")
        src = x.get("source") or x.get("url") or x.get("file") or x.get("path")
        if not src:
            raise ComposeError(f"piece {i} names no source")
        out.append(Piece(source=src, start=x.get("start"), end=x.get("end"), id=str(x.get("id") or x.get("document_id") or "")))
    return out
