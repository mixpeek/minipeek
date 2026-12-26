"""Reading blobs and cutting video, with ffmpeg and nothing else."""

from __future__ import annotations

from . import defaults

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
    """A blob reference (https URL, file path, file:// URL, data: URI or Mixpeek sample key) as a local file, fetched once."""
    if ref.startswith("file://"):
        return Path(ref[7:])
    if not ref.startswith(("http://", "https://", "data:")):
        p = Path(ref).expanduser()
        if p.exists():
            return p
        from . import samples

        if not samples.is_sample_key(ref):
            raise FileNotFoundError(f"blob {ref!r} is not a URL and no file is at that path")
        # a Mixpeek sample key, as a manifest's seed names one: built once from its public source, as Mixpeek's
        # sample bucket holds it
        dest = cache_dir() / "samples" / ref[len(samples.PREFIX):]
        if not dest.exists():
            data = samples.build(ref)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
        return dest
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


def keep_bytes(data: bytes, suffix: str) -> Path:
    """Bytes as a file in the cache, named by their content, so a document can point at them (a thumbnail, say)."""
    dest = cache_dir() / f"blob_{hashlib.sha256(data).hexdigest()[:24]}{suffix}"
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    return dest


def read_bytes(ref: str) -> bytes:
    return local_path(ref).read_bytes()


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


def _streams_span(d: dict) -> float | None:
    """Seconds from the first audio or video stream's start to the last one's end; None unless every such stream
    states both (Mixpeek's ffmpeg tasks._streams_span)."""
    starts, ends = [], []
    for st in d.get("streams", []):
        if st.get("codec_type") not in ("video", "audio"):
            continue
        try:
            a, n = float(st["start_time"]), float(st["duration"])
        except (KeyError, TypeError, ValueError):
            return None
        if n <= 0 or a != a or n != n:
            return None
        starts.append(a)
        ends.append(a + n)
    return max(ends) - min(starts) if starts else None


def container_duration(d: dict) -> float:
    """The file's duration as Mixpeek's multimodal_extractor reads it (tasks._get_video_duration): the container's
    (format) duration, capped at the span its streams cover, else the video stream's duration."""
    fmt = d.get("format", {}).get("duration")
    if fmt is not None:
        span = _streams_span(d)
        return min(float(fmt), span) if span else float(fmt)
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video" and "duration" in s), None)
    return float(v["duration"]) if v else 0.0


def video_info(path: str) -> dict:
    d = probe(str(path))
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
    num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return {"duration": container_duration(d), "width": v.get("width"),
            "height": v.get("height"), "fps": round(fps, 3) if fps else None}


#: mjpeg is full-range; ffmpeg 7+ refuses to encode it from limited-range yuv420p ("Non full-range YUV is
#: non-standard"), which is what most mp4s decode to. The quality is fixed: left to itself ffmpeg holds a stream of
#: JPEGs to a bitrate, so every frame after the first was coarser than the same frame read alone.
MJPEG = ["-pix_fmt", "yuvj420p", "-c:v", "mjpeg", "-q:v", "3"]


def frame_at(path: str, t: float, width: int = 512) -> bytes:
    """One JPEG frame at t seconds.

    A time within the last frame of the file (a scene that ends at the end) seeks past the last frame and reads
    nothing, so it steps back to the last frame there is before giving up.
    """
    err = b""
    for back in (0.0, 0.1, 0.5):
        p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(t - back, 0):.3f}", "-i", str(path), "-frames:v", "1",
                            "-vf", f"scale={width}:-2", "-f", "image2", *MJPEG, "pipe:1"], capture_output=True, timeout=120)
        if p.returncode == 0 and p.stdout:
            return p.stdout
        err = p.stderr
        if t - back <= 0:
            break
    raise ValueError(f"ffmpeg could not read a frame at {t:.2f} s of {path}: {err.decode()[:300]}")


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
                        "-f", "image2pipe", *MJPEG, "pipe:1"], capture_output=True, timeout=600)
    got = split_jpegs(p.stdout) if p.returncode == 0 else []
    if len(got) != len(set(idx)):
        return [frame_at(str(path), t, width) for t in times]
    by = dict(zip(sorted(set(idx)), got))
    return [by[n] for n in idx]


def is_picture(path: str | Path) -> bool:
    """Whether a file is a still image, read by ffprobe, so the answer does not depend on Pillow being installed."""
    try:
        name = probe(str(path)).get("format", {}).get("format_name") or ""
    except ValueError:
        return False
    return name == "image2" or name.endswith("_pipe")


def is_video(path: str | Path) -> bool:
    """Whether a file has moving pictures: a video stream that lasts."""
    if is_picture(path):
        return False
    try:
        info = video_info(str(path))
    except (ValueError, OSError):
        return False
    return bool(info.get("width")) and info["duration"] > 0


def _dhash(jpeg: bytes) -> int:
    """Mixpeek's frame_dhash (engine/inference/frame_sampling.py): 64 bits, pixel brighter than its left neighbour."""
    import io

    try:
        from PIL import Image
    except ImportError as e:
        raise ValueError("reading a video's distinct frames needs Pillow: pip install 'minipeek[models]'") from e
    with Image.open(io.BytesIO(jpeg)) as im:
        px = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = bits << 1 | (px[r * 9 + c + 1] > px[r * 9 + c])
    return bits


def distinct_frames(path: str, fps: float = 1.0, max_frames: int = 1000,
                    max_duration: float = 3600.0) -> list[tuple[float, float, bytes]]:
    """A video as its visually distinct frames, (start, end, jpeg), by Mixpeek's image_extractor rules
    (video_frame_expander.py): one sample a second, spread out when that would pass max_frames, and a sample dropped
    when its hash is within 5 bits of one already kept. A frame ends where the next kept one starts."""
    covered = min(duration(str(path)), max_duration)
    rate = min(fps, max_frames / covered) if covered > 0 else fps
    step = 1.0 / rate
    times = [i * step for i in range(max(1, min(max_frames, int(covered * rate))))]
    kept: list[tuple[float, bytes]] = []
    seen: list[int] = []
    for t, jpeg in zip(times, frames_at(str(path), times, 1024)):
        h = _dhash(jpeg)
        if any(bin(h ^ k).count("1") <= 5 for k in seen):
            continue
        seen.append(h)
        kept.append((t, jpeg))
    last = times[-1] + step
    return [(t, kept[i + 1][0] if i + 1 < len(kept) else last, jpeg) for i, (t, jpeg) in enumerate(kept)]


def cut(path: str, start: float, end: float) -> Path:
    """The [start, end) span of a video as its own file, with its sound, kept in the cache (as Mixpeek's segment clips:
    a piece's own clip is what the speech and sound models read next)."""
    key = hashlib.sha256(f"{path}:{start:.3f}:{end:.3f}:av".encode()).hexdigest()[:24]
    dest = cache_dir() / f"seg_{key}.mp4"
    if not dest.exists():
        with tempfile.NamedTemporaryFile(suffix=".mp4", dir=cache_dir(), delete=False) as tmp:
            pass
        p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(path), "-t",
                            f"{max(end - start, 0.05):.3f}", "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac",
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


# ---- words in the media: speech, text in the picture, text in a PDF -------------------------------------------------

def _tool(name: str) -> str:
    import shutil

    p = shutil.which(name)
    if not p:
        raise FileNotFoundError(f"{name} is not installed (minipeek runs it for this parameter)")
    return p


def transcript(path: str, model: str | None = None) -> list[dict]:
    """Speech in a video or audio file as timed segments [{start, end, text}], from the speech model, once per file and model.

    The whole file is transcribed once and a segment's words are read from it by time, so cutting a file into many
    segments costs one transcription."""
    model = model or os.environ.get(defaults.get("speech.env_model")) or defaults.get("speech.default_model")
    st = Path(path).stat()
    key = hashlib.sha256(f"{Path(path).resolve()}:{st.st_size}:{st.st_mtime_ns}:{model}".encode()).hexdigest()[:24]
    dest = cache_dir() / f"transcript-{key}.json"
    if not dest.exists():
        if not probe(str(path)).get("streams") or not any(s.get("codec_type") == "audio" for s in probe(str(path))["streams"]):
            segs: list[dict] = []
        else:
            segs = _speech_library(str(path), model)
            if segs is None:  # the library is not installed: the speech program
                with tempfile.TemporaryDirectory() as td:
                    p = subprocess.run([_tool(defaults.get("speech.program")), str(path), "--model", model, "--output_format", "json", "--output_dir", td,
                                        "--threads", os.environ.get("MINIPEEK_THREADS") or "4", "--fp16", "False", "--verbose", "False"],
                                       capture_output=True, text=True, timeout=7200)
                    out = Path(td) / (Path(path).stem + ".json")
                    if p.returncode != 0 or not out.exists():
                        raise ValueError(f"{defaults.get('speech.program')} could not transcribe {path}: {p.stderr.strip()[-300:]}")
                    segs = [{"start": round(s["start"], 3), "end": round(s["end"], 3), "text": s["text"].strip()}
                            for s in json.loads(out.read_text()).get("segments", [])]
        dest.write_text(json.dumps(segs))
    return json.loads(dest.read_text())


def _speech_library(path: str, model: str) -> list[dict] | None:
    """Transcribe with the speech library the data names (contract/local.json, speech.library) when it is installed: the
    same models by the same names, int8 on the CPU, several times faster than the speech program. None when it is not
    installed."""
    try:
        defaults.lib("speech.library")
    except ImportError:
        return None
    m = _speech_model(model)
    segs, _ = m.transcribe(path, vad_filter=True, language=os.environ.get(defaults.get("speech.env_language")) or None)
    return [{"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()} for s in segs if s.text.strip()]


@lru_cache(maxsize=2)
def _speech_model(name: str):
    return defaults.lib("speech.library")(name, device="cpu", compute_type="int8", cpu_threads=int(os.environ.get("MINIPEEK_THREADS") or 8))


def words_between(segs: list[dict], a: float, b: float) -> str:
    """The transcript's words in [a, b): a segment counts when its middle falls inside."""
    return " ".join(s["text"] for s in segs if a <= (s["start"] + s["end"]) / 2 < b).strip()


def ocr(image: bytes) -> str:
    """Text in a picture, from the OCR program, once per image."""
    key = hashlib.sha256(image).hexdigest()[:24]
    dest = cache_dir() / f"ocr2-{key}.txt"  # ocr2: read in grey (the program read nothing off a coloured frame's label)
    if not dest.exists():
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            try:  # the OCR program binarises a colour picture badly: dark text on a white label over yellow came back empty
                import io

                from PIL import Image

                Image.open(io.BytesIO(image)).convert("L").save(f, format="PNG")
            except Exception:
                f.write(image)
            f.flush()
            p = subprocess.run([_tool(defaults.get("ocr.program")), f.name, "-", *defaults.get("ocr.args")], capture_output=True, text=True, timeout=120,
                               env={**os.environ, "OMP_THREAD_LIMIT": "1"})
        if p.returncode != 0:
            raise ValueError(f"{defaults.get('ocr.program')} failed: {p.stderr.strip()[:300]}")
        dest.write_text(" ".join(p.stdout.split()))
    return dest.read_text()


def pdf_text(path: str) -> str:
    """A PDF's text, its pages separated by form feeds (what text_extractor's split_by pages splits on)."""
    p = subprocess.run([_tool("pdftotext"), "-layout", str(path), "-"], capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise ValueError(f"pdftotext could not read {path}: {p.stderr.strip()[:300]}")
    return p.stdout


#: Widths a thumbnail may be asked at, so a caller can't fill the cache with one entry per pixel.
THUMB_MIN, THUMB_MAX = 16, 4096


def thumbnail(path: Path, width: int, cache_root: Path | None = None) -> Path:
    """``path`` no wider than ``width``: a JPEG made once and kept under ``cache_root/thumbs`` (keyed by the file, its
    size and mtime, and the width; media's cache by default), or ``path`` itself when it is no wider already, is not a still image, or Pillow is
    missing. A 200 px grid of 1,024 px previews loaded about five times the pixels it showed (amux Photos, 12-26)."""
    width = max(THUMB_MIN, min(THUMB_MAX, int(width)))
    try:
        st = path.stat()
    except OSError:
        return path
    key = hashlib.sha256(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{width}".encode()).hexdigest()[:32]
    out = (cache_root or cache_dir()) / "thumbs" / key[:2] / f"{key}.jpg"
    if out.exists():
        return out
    try:
        from PIL import Image

        with Image.open(path) as img:
            if getattr(img, "is_animated", False) or img.width <= width:
                return path
            img.thumbnail((width, max(1, round(img.height * width / img.width))))
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
            img.save(tmp, "JPEG", quality=82, optimize=True)
            os.replace(tmp, out)
            return out
    except Exception:  # noqa: BLE001 - not an image Pillow reads (a video, a PDF): serve the file itself
        return path
