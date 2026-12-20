"""A manifest seed's Mixpeek sample key (samples/<set>/<name>) reads as a file here, as it does on Mixpeek.

Mixpeek's sample bucket is not public, so minipeek builds each sample from the public source Mixpeek's seeder
builds it from (minipeek/samples.py). The set lists are copied from Mixpeek's
server/ops/units/scripts/sample_sets/; the freshness test compares them with a mixpeek checkout (MIXPEEK_REPO,
default ../mixpeek) when one is there. Fix a drift by copying the files over.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from minipeek import media, samples

ROOT = Path(__file__).resolve().parents[1]
CLOUD = Path(os.environ.get("MIXPEEK_REPO") or ROOT.parent / "mixpeek") / "server" / "ops" / "units" / "scripts" / "sample_sets"


@pytest.mark.skipif(not CLOUD.exists(), reason="needs a mixpeek checkout (MIXPEEK_REPO)")
def test_the_sample_sets_are_mixpeeks():
    cloud = {p.name: json.loads(p.read_text()) for p in CLOUD.glob("*.json")}
    here = {p.name: json.loads(p.read_text()) for p in samples.SETS.glob("*.json")}
    assert here == cloud


def test_every_key_a_template_seeds_is_in_a_set():
    # the keys Mixpeek's templates seed today
    for key in ("samples/starter/clips/norelco-speed.mp4", "samples/starter/images/mustang-san-francisco.jpg"):
        assert samples.entry(key)["source"] in ("archive", "commons", "gutenberg")


def test_a_sample_key_is_built_once_into_the_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("MINIPEEK_CACHE", str(tmp_path))
    calls = []
    monkeypatch.setattr(samples, "build", lambda ref: calls.append(ref) or b"clip-bytes")
    p = media.local_path("samples/starter/clips/norelco-speed.mp4")
    assert p.read_bytes() == b"clip-bytes" and p.name == "norelco-speed.mp4"
    assert media.local_path("samples/starter/clips/norelco-speed.mp4") == p
    assert calls == ["samples/starter/clips/norelco-speed.mp4"]


def test_a_key_in_no_set_names_the_sets():
    with pytest.raises(FileNotFoundError, match="starter"):
        media.local_path("samples/starter/clips/no-such-clip.mp4")
    with pytest.raises(FileNotFoundError, match="is not a URL and no file"):
        media.local_path("clips/no-such-clip.mp4")


def test_a_clip_is_cut_with_the_seeders_flags(monkeypatch):
    seen = {}
    monkeypatch.setattr(samples, "source_urls", lambda e: ["https://archive.org/download/x/y.mp4"])
    monkeypatch.setattr(samples, "_get", lambda url, timeout=300: b"film")
    monkeypatch.setattr(samples, "cut_clip", lambda data, clip, suffix: seen.update(clip=clip, suffix=suffix) or b"cut")
    assert samples.build("samples/starter/clips/norelco-speed.mp4") == b"cut"
    assert seen == {"clip": {"start": 47.6, "duration": 12}, "suffix": ".mp4"}
