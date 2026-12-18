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
    text = extract._ocr_spans(str(v), [(0.0, 6.0)])[(0.0, 6.0)][0]
    assert "OPENING" in text and "CLOSING" in text  # the middle frame alone is the blank card
    assert text.count("OPENING") == 1  # read on two frames, kept once


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("tesseract")), reason="needs ffmpeg and tesseract")
def test_a_video_in_many_pieces_is_decoded_once_for_its_text(tmp_path, monkeypatch):
    """Each piece used to start its own read from the top of the file, so 1 s pieces cost the square of the length."""
    from minipeek import media

    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=8:s=320x240:r=10", "-pix_fmt", "yuv420p", str(v)], check=True)
    reads = []
    frames_at = media.frames_at
    monkeypatch.setattr(media, "frames_at", lambda path, ts, width=512: reads.append(len(ts)) or frames_at(path, ts, width))
    coll = {"collection_id": "c", "collection_name": "c"}
    fe = {"feature_extractor_name": "multimodal_extractor", "version": "v1", "input_mappings": {"video": "video"}}
    p = {"split_method": "time", "time_split_interval": 1, "run_ocr": True, "run_multimodal_embedding": False}
    docs = extract._multimodal_rows([{"object_id": "o", "video": str(v)}], coll, fe, p, False, "v", None)
    assert len(docs) == 8 and all("ocr_text" in d for d in docs)
    assert reads == [8, 8]  # the middle frames, then the frames OCR reads


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_frame_is_the_same_read_with_others_or_alone(tmp_path):
    from minipeek import media

    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=d=6:s=1280x720:r=10", "-pix_fmt", "yuv420p", str(v)], check=True)
    times = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    assert media.frames_at(str(v), times, 1024) == [media.frames_at(str(v), [t], 1024)[0] for t in times]
