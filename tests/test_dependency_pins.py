"""The models extra must not resolve a tokenizers release embed.py cannot drive.

tokenizers 1.0 dropped Tokenizer.enable_padding. With an open upper bound a fresh install got 1.0,
every ONNX text model failed to load, and search silently used the hash embedder (2026-12-16)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _models_extra() -> str:
    text = (ROOT / "pyproject.toml").read_text()
    return re.search(r'^models = \[(.*)\]$', text, re.M).group(1)


def test_tokenizers_is_capped_below_1_while_embed_uses_the_0x_api():
    spec = next(s.strip().strip('"') for s in _models_extra().split('",') if "tokenizers" in s)
    uses_0x_api = "enable_padding" in (ROOT / "minipeek" / "embed.py").read_text()
    assert not uses_0x_api or "<1" in spec, f"embed.py calls enable_padding but the models extra allows {spec!r}"
