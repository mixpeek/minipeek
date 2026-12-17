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
