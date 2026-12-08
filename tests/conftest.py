import os
import subprocess
from pathlib import Path

import pytest

os.environ.setdefault("MINIPEEK_EMBEDDINGS", "hash")
# explore looks the registry up by default; tests stay offline unless one turns it on
os.environ.setdefault("MINIPEEK_REGISTRY", "off")
for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "MINIPEEK_LLM"):
    os.environ.pop(k, None)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def make_video(path: Path, colors: list[str], each: float = 3.0) -> Path:
    """A test video: one solid colour per scene, `each` seconds apiece."""
    inputs, filt = [], []
    for i, c in enumerate(colors):
        inputs += ["-f", "lavfi", "-i", f"color=c={c}:s=160x120:d={each}:r=10"]
        filt.append(f"[{i}:v]")
    cmd = ["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", "".join(filt) + f"concat=n={len(colors)}:v=1:a=0",
           "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "store"))
    monkeypatch.setenv("MINIPEEK_CACHE", str(tmp_path / "cache"))
    return tmp_path


@pytest.fixture()
def videos(tmp_path):
    return [make_video(tmp_path / "a.mp4", ["red", "blue"]), make_video(tmp_path / "b.mp4", ["green", "white", "black"])]
