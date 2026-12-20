"""Mixpeek's sample keys (samples/<set>/<name>) as local files, read from each file's public source.

A manifest's seed names a sample as ``samples/starter/clips/norelco-speed.mp4``. On Mixpeek that key is an object in
Mixpeek's sample bucket, which is not public. Every file in it is public domain or CC0 and is built from a public
source by Mixpeek's seeder (ops/units/scripts/seed_samples.py), from the lists in contract/sample_sets/<set>.json
(copied from server/ops/units/scripts/sample_sets/; tests/test_sample_sets.py fails when they drift). minipeek
builds the same file from the same source: a Commons photo at its 1600 px rendering, an archive.org file, a Project
Gutenberg text, and a clip cut with the seeder's own ffmpeg flags. Each is fetched once into the cache.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

SETS = Path(__file__).resolve().parent / "contract" / "sample_sets"
PREFIX = "samples/"


def is_sample_key(ref: str) -> bool:
    return isinstance(ref, str) and ref.startswith(PREFIX)


@lru_cache(maxsize=None)
def sample_set(name: str) -> dict[str, dict]:
    p = SETS / f"{name}.json"
    if not p.exists():
        return {}
    return {f["name"]: f for f in json.loads(p.read_text())["files"]}


def entry(ref: str) -> dict:
    """The sample set entry a key names, or a FileNotFoundError naming the sets there are."""
    parts = ref[len(PREFIX):].split("/", 1)
    if len(parts) == 2:
        e = sample_set(parts[0]).get(parts[1])
        if e is not None:
            return e
    have = sorted(p.stem for p in SETS.glob("*.json"))
    raise FileNotFoundError(f"blob {ref!r} is not in Mixpeek's sample sets ({', '.join(have)}): "
                            "a sample key is samples/<set>/<name> from one of them")


def _get(url: str, timeout: int = 300) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "minipeek (https://github.com/mixpeek/minipeek)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _gutenberg_mirror(ref: str) -> str:
    # as the seeder: Project Gutenberg's own mirror, laid out by the id's digits (1661 is 1/6/6/1661/)
    digits = "/".join(ref[:-1]) or "0"
    return f"https://gutenberg.pglaf.org/{digits}/{ref}/{ref}-0.txt"


def source_urls(e: dict) -> list[str]:
    """Where the seeder reads the file, first choice first."""
    source, ref = e["source"], e["ref"]
    if source == "commons":
        q = urllib.parse.urlencode({"action": "query", "format": "json", "titles": ref, "prop": "imageinfo",
                                    "iiprop": "url", "iiurlwidth": 1600})
        page = next(iter(json.loads(_get(f"https://commons.wikimedia.org/w/api.php?{q}", 60))["query"]["pages"].values()))
        info = (page.get("imageinfo") or [{}])[0]
        image = e["name"].lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        url = (info.get("thumburl") if image else None) or info.get("url")
        if not url:
            raise FileNotFoundError(f"Commons has no file {ref!r}")
        return [url]
    if source == "archive":
        ident, filename = ref.split("/", 1)
        return [f"https://archive.org/download/{ident}/{urllib.parse.quote(filename)}"]
    if source == "gutenberg":
        return [f"https://www.gutenberg.org/cache/epub/{ref}/pg{ref}.txt", _gutenberg_mirror(ref)]
    raise FileNotFoundError(f"sample source {source!r} is not one minipeek reads")


def cut_clip(data: bytes, clip: dict, suffix: str) -> bytes:
    """The seeder's clip: ``duration`` seconds from ``start``, re-encoded with its ffmpeg flags."""
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / f"in{suffix}", Path(d) / f"out{suffix}"
        src.write_bytes(data)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(clip["start"]), "-i", str(src),
                        "-t", str(clip["duration"]), "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-movflags", "+faststart", str(out)],
                       check=True, capture_output=True, timeout=300)
        return out.read_bytes()


def build(ref: str) -> bytes:
    """The sample file's bytes, as Mixpeek's sample bucket holds them."""
    e = entry(ref)
    err: Exception | None = None
    for url in source_urls(e):
        try:
            data = _get(url)
            break
        except OSError as x:
            err = x
    else:
        raise FileNotFoundError(f"sample {ref!r}: its source did not answer ({err})")
    if e.get("clip"):
        data = cut_clip(data, e["clip"], Path(e["name"]).suffix)
    return data
