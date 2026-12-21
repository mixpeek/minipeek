"""A media file's facts, read by decoding it, as answers to score an extractor against (truth: source).

None of these values comes from a header field that a reader might copy. Running time is
the end of the last decoded frame of any stream, less the start of the first, from the
timestamps the decoder hands out. The frame is the first decoded picture after its
rotation is applied and its pixels are made square, which is what a player shows.

    minipeek facts clips/*.mp4 --key clips.key.yaml --dataset clips
    minipeek measure clips.key.yaml predicted.json --split heldout

Each object's running time may be off by half of one of its own frames (``within``), the
finest a frame-based reader can be right to. Width and height must be exact.
"""
from __future__ import annotations

import hashlib
import re
import statistics
import subprocess
from fractions import Fraction
from pathlib import Path

FIELDS = ("duration_seconds", "width_pixels", "height_pixels")


class FactsError(ValueError):
    pass


def _frames(path: str, stream: str, seconds: int) -> list[tuple[Fraction, Fraction]]:
    """Every decoded frame of one stream as (start, length) in seconds."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", path, "-map", f"0:{stream}",
                        "-f", "framemd5", "-"], capture_output=True, text=True, timeout=seconds)
    if p.returncode or "#tb 0:" not in p.stdout:
        return []
    base = Fraction(re.search(r"#tb 0: (\d+/\d+)", p.stdout)[1])
    rows = [ln.split(",") for ln in p.stdout.splitlines() if ln and not ln.startswith("#")]
    return [(int(r[2]) * base, int(r[3]) * base) for r in rows]


def frame(path: str, seconds: int = 120) -> tuple[int, int]:
    """Width and height of the first picture as shown: rotated, with square pixels."""
    p = subprocess.run(["ffmpeg", "-v", "info", "-nostdin", "-threads", "1", "-i", path, "-map", "0:v:0", "-frames:v", "1",
                        "-vf", "scale=round(iw*sar):ih,setsar=1,showinfo", "-f", "null", "-"],
                       capture_output=True, text=True, timeout=seconds)
    m = re.search(r"Parsed_showinfo.* s:(\d+)x(\d+)", p.stderr)
    if not m:
        raise FactsError(f"{path}: no picture decoded")
    return int(m[1]), int(m[2])


def read(path: str | Path, seconds: int = 600) -> dict:
    """One object of an answer key: its values, how far each may be off, and the file's digest."""
    path = str(path)
    video, audio = _frames(path, "v:0?", seconds), _frames(path, "a:0?", seconds)
    spans = [(min(s for s, _ in f), max(s + d for s, d in f)) for f in (video, audio) if f]
    if not spans:
        raise FactsError(f"{path}: nothing decoded")
    finest = statistics.median(float(d) for _, d in (video or audio) if d > 0) if any(d > 0 for _, d in video or audio) else 0.0
    values = {"duration_seconds": round(float(max(e for _, e in spans) - min(s for s, _ in spans)), 4)}
    if video:
        values["width_pixels"], values["height_pixels"] = frame(path)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return {"values": values, "within": {"duration_seconds": round(finest / 2, 4)}, "sha256": digest.hexdigest()}


def key(paths: list[str | Path], dataset: str, version: int = 1, heldout: list[str] | None = None) -> tuple[dict, dict]:
    """An answer key with truth: source, one object per file named by its stem, and the files' digests beside it."""
    objects, digests = {}, {}
    for p in paths:
        oid = Path(p).stem
        if oid in objects:
            raise FactsError(f"two files are named {oid}")
        got = read(p)
        digests[oid] = got.pop("sha256")
        objects[oid] = got
    out = {"dataset": dataset, "version": version, "truth": "source", "primary": "value_accuracy", "objects": objects}
    if heldout:
        out["heldout_ids"] = list(heldout)
    return out, digests
