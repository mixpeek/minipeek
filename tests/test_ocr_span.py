"""OCR reads the text on screen across a whole span, not only its middle frame (it used to miss text shown only at the
start or end of a segment)."""
import shutil
import subprocess

import pytest

from minipeek import extract


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("tesseract")), reason="needs ffmpeg and tesseract")
def test_text_at_the_start_and_end_of_a_span_is_read(tmp_path, monkeypatch):
    from PIL import Image, ImageDraw, ImageFont

    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    font = ImageFont.load_default(size=110)
    for i in range(6):  # one frame a second: OPENING for 2 s, a blank card, CLOSING for the last 2 s
        im = Image.new("RGB", (1280, 720), "white")
        word = "OPENING" if i < 2 else ("CLOSING" if i >= 4 else "")
        ImageDraw.Draw(im).text((260, 300), word, fill="black", font=font)
        im.save(tmp_path / f"f{i}.png")
    v = tmp_path / "cards.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-framerate", "1", "-i", str(tmp_path / "f%d.png"), "-r", "25", "-pix_fmt", "yuv420p",
                    "-c:v", "libx264", str(v)], check=True)
    text = extract._ocr_span(str(v), 0.0, 6.0, {})
    assert "OPENING" in text and "CLOSING" in text  # the middle frame alone is the blank card
    assert text.count("OPENING") == 1  # read on two frames, kept once
