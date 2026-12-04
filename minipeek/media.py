"""Reading blobs and cutting video, with ffmpeg and nothing else."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path


def cache_dir() -> Path:
    d = Path(os.environ.get("MINIPEEK_CACHE") or Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek") / ".cache")
    d.mkdir(parents=True, exist_ok=True)
    return d


def local_path(ref: str) -> Path:
    """A blob reference (https URL, file path, file:// URL or data: URI) as a local file, fetched once."""
    if ref.startswith("file://"):
        return Path(ref[7:])
    if not ref.startswith(("http://", "https://", "data:")):
        p = Path(ref).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"blob {ref!r} is not a URL and no file is at that path")
        return p
    key = hashlib.sha256(ref.split("?")[0].encode() if ref.startswith("http") else ref.encode()).hexdigest()[:24]
    suffix = Path(ref.split("?")[0]).suffix[:8] if ref.startswith("http") else ""
    dest = cache_dir() / (key + suffix)
    if not dest.exists():
        if ref.startswith("data:"):
            data = base64.b64decode(ref.split(",", 1)[1])
        else:
            req = urllib.request.Request(ref, headers={"User-Agent": "minipeek"})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    return dest


def read_bytes(ref: str) -> bytes:
    return local_path(ref).read_bytes()


def sniff_mime(data: bytes) -> str | None:
    """A media file's type from its first bytes, for a blob served or named without one."""
    h = data[:64]
    if h[4:8] == b"ftyp":
        import re

        if h[8:11] == b"M4A" or (re.search(rb"hdlr.{8}soun", data, re.S) and not re.search(rb"hdlr.{8}vide", data, re.S)):
            return "audio/mp4"  # an MP4 with only a sound track, whatever its brand says
        return "video/quicktime" if h[8:10] == b"qt" else "video/mp4"
    for sig, mime in ((b"\x1aE\xdf\xa3", "video/webm"), (b"\xff\xd8\xff", "image/jpeg"), (b"\x89PNG", "image/png"),
                      (b"GIF8", "image/gif"), (b"ID3", "audio/mpeg"), (b"fLaC", "audio/flac"), (b"OggS", "audio/ogg")):
        if h.startswith(sig):
            return mime
    if h[:4] == b"RIFF":
        return {b"WAVE": "audio/wav", b"WEBP": "image/webp", b"AVI ": "video/x-msvideo"}.get(h[8:12])
    if h[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "audio/mpeg"
    if h[:2] in (b"\xff\xf1", b"\xff\xf9"):
        return "audio/aac"
    return None


@lru_cache(maxsize=512)
def probe(path: str) -> dict:
    p = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                       capture_output=True, text=True, timeout=120)
    if p.returncode != 0:
        raise ValueError(f"ffprobe could not read {path}: {p.stderr.strip()[:300]}")
    return json.loads(p.stdout)


def duration(path: str) -> float:
    d = probe(str(path))
    return float(d.get("format", {}).get("duration") or 0.0)


def video_info(path: str) -> dict:
    d = probe(str(path))
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
    num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {"duration": float(d.get("format", {}).get("duration") or 0.0), "width": v.get("width"),
            "height": v.get("height"), "fps": round(fps, 3) if fps else None}


def frame_at(path: str, t: float, width: int = 512) -> bytes:
    """One JPEG frame at t seconds."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", str(path), "-frames:v", "1", "-vf",
                        f"scale={width}:-2", "-f", "image2", "-c:v", "mjpeg", "pipe:1"], capture_output=True, timeout=120)
    if p.returncode != 0 or not p.stdout:
        raise ValueError(f"ffmpeg could not read a frame at {t:.2f} s of {path}: {p.stderr.decode()[:300]}")
    return p.stdout


def split_jpegs(data: bytes) -> list[bytes]:
    out, i = [], 0
    while True:
        a = data.find(b"\xff\xd8", i)
        if a < 0:
            return out
        b = data.find(b"\xff\xd9", a)
        if b < 0:
            return out
        out.append(data[a: b + 2])
        i = b + 2


def frames_at(path: str, times: list[float], width: int = 512) -> list[bytes]:
    """One JPEG per time, from a single ffmpeg pass (a process per frame is most of a small batch's time)."""
    if not times:
        return []
    fps = video_info(str(path))["fps"] or 25.0
    idx = [max(0, int(round(t * fps))) for t in times]
    expr = "+".join(f"eq(n\\,{n})" for n in sorted(set(idx)))
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select='{expr}',scale={width}:-2", "-vsync", "0",
                        "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"], capture_output=True, timeout=600)
    got = split_jpegs(p.stdout) if p.returncode == 0 else []
    if len(got) != len(set(idx)):
        return [frame_at(str(path), t, width) for t in times]
    by = dict(zip(sorted(set(idx)), got))
    return [by[n] for n in idx]


def cut(path: str, start: float, end: float) -> Path:
    """The [start, end) span of a video as its own file, kept in the cache."""
    key = hashlib.sha256(f"{path}:{start:.3f}:{end:.3f}".encode()).hexdigest()[:24]
    dest = cache_dir() / f"seg_{key}.mp4"
    if not dest.exists():
        with tempfile.NamedTemporaryFile(suffix=".mp4", dir=cache_dir(), delete=False) as tmp:
            pass
        p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(path), "-t",
                            f"{max(end - start, 0.05):.3f}", "-c:v", "libx264", "-preset", "veryfast", "-an",
                            tmp.name], capture_output=True, timeout=600)
        if p.returncode != 0:
            Path(tmp.name).unlink(missing_ok=True)
            raise ValueError(f"ffmpeg could not cut {start:.2f}-{end:.2f} s of {path}: {p.stderr.decode()[:300]}")
        os.replace(tmp.name, dest)
    return dest


def scene_cuts(path: str, threshold: float = 0.3) -> list[float]:
    """Times where the picture changes by more than threshold (ffmpeg's scene score)."""
    p = subprocess.run(["ffmpeg", "-v", "info", "-i", str(path), "-vf", f"select='gt(scene,{threshold})',showinfo",
                        "-f", "null", "-"], capture_output=True, text=True, timeout=900)
    out = []
    for line in p.stderr.splitlines():
        if "showinfo" in line and "pts_time:" in line:
            try:
                out.append(float(line.split("pts_time:")[1].split()[0]))
            except (IndexError, ValueError):
                pass
    return sorted(set(round(t, 3) for t in out))


@lru_cache(maxsize=256)
def scene_cuts_cached(path: str, threshold: float = 0.3) -> tuple[float, ...]:
    """scene_cuts, once per video and threshold: every layer that cuts at scenes reuses it."""
    return tuple(scene_cuts(path, threshold))
