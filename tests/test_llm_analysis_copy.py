"""A video over Gemini's inline cap is sent as a smaller analysis copy, as Mixpeek reads a resampled copy (it used to
fail the description with "inline video is capped at 18 MB")."""
import base64
import shutil
import subprocess

import pytest

from minipeek import llm


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_over_the_cap_sends_an_analysis_copy(tmp_path, monkeypatch):
    src = tmp_path / "tall.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1080x1920:rate=30", "-t", "2", "-c:v", "libx264",
                    "-b:v", "20M", str(src)], check=True)
    size = src.stat().st_size
    monkeypatch.setattr(llm, "INLINE_VIDEO_CAP", size - 1)  # the source is over the cap, its 720 px copy is not
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    sent = {}

    def post(url, body, headers):
        sent["bytes"] = len(base64.b64decode(body["contents"][0]["parts"][0]["inline_data"]["data"]))
        return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    monkeypatch.setattr(llm, "_post", post)
    raw, _ = llm.generate("describe", video=str(src))
    assert raw == "ok"
    assert 0 < sent["bytes"] < size


# The recipe and the threshold are the same as Mixpeek's, in server/shared/inference/ffmpeg/analysis_copy.py
# (ANALYSIS_COPY_ARGS, ANALYSIS_COPY_MAX_BYTES, ANALYSIS_COPY_SECONDS), so one manifest sends a model the same input on
# both. They are written out here on purpose: change them only together with that file.
RECIPE = ["-vf", "scale='if(gt(iw,ih),720,-2)':'if(gt(iw,ih),-2,720)'", "-c:v", "libx264", "-preset", "veryfast",
          "-b:v", "2M", "-maxrate", "2M", "-bufsize", "4M", "-c:a", "aac", "-b:a", "96k"]
MAX_BYTES = 18_000_000


def test_the_recipe_is_mixpeeks(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    src, ran = tmp_path / "a.mp4", {}
    src.write_bytes(b"x")

    def run(argv, **kw):
        ran.update(argv=argv, timeout=kw.get("timeout"))
        open(argv[-1], "wb").close()
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(subprocess, "run", run)
    llm.analysis_copy(str(src))
    argv = ran["argv"]
    assert argv[argv.index("-i") + 1] == str(src)
    assert argv[argv.index("-i") + 2:-1] == RECIPE and ran["timeout"] == 900


@pytest.mark.parametrize("size,copied", [(MAX_BYTES, False), (MAX_BYTES + 1, True)])
def test_the_threshold_is_mixpeeks(tmp_path, monkeypatch, size, copied):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    src, small, made = tmp_path / "a.mp4", tmp_path / "small.mp4", []
    src.write_bytes(bytes(size))
    small.write_bytes(b"copy")
    monkeypatch.setattr(llm, "analysis_copy", lambda v: made.append(v) or small)
    monkeypatch.setattr(llm, "_post", lambda *a: {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})
    assert llm.generate("describe", video=str(src))[0] == "ok"
    assert bool(made) is copied
