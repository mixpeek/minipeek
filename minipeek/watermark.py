"""Invisible watermarks with the watermark library the data names (contract/local.json, watermark; variant Q, BCH_SUPER
error correction by default), the settings a
customer's evaluation measured (12-10).

    embed(image_bytes, payload)        -> PNG bytes carrying the payload (a bit string, "0101...")
    decode(image_bytes)                -> {"present": bool, "payload": "0101..." or None, "method", "model_type"}

Decoding runs at extraction: image_extractor with parameters.watermark {method: <the library's name>, model_type: Q} writes a
`watermark` field on each document, so attribute_filter on watermark.present finds marked images. Embedding is a
library call and `minipeek watermark embed`, since it makes new media rather than indexing it.
"""
from __future__ import annotations

from . import defaults

import io
from functools import lru_cache

ENCODINGS = ("BCH_SUPER", "BCH_5", "BCH_4", "BCH_3")


class WatermarkError(ValueError):
    pass


@lru_cache(maxsize=4)
def _tm(model_type: str = "Q", encoding: str = "BCH_SUPER"):
    try:
        Mark = defaults.lib("watermark.library")
    except ImportError:
        raise WatermarkError("watermarks need the watermark library (pip install 'minipeek[watermark]')") from None
    if encoding not in ENCODINGS:
        raise WatermarkError(f"encoding is one of {', '.join(ENCODINGS)}")
    return Mark(verbose=False, model_type=model_type, encoding_type=getattr(Mark.Encoding, encoding))


def _image(data: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(data)).convert("RGB")


def embed(data: bytes, payload: str, model_type: str = "Q", encoding: str = "BCH_SUPER") -> bytes:
    if not payload or set(payload) - {"0", "1"}:
        raise WatermarkError("payload is a bit string such as 0101...")
    tm = _tm(model_type, encoding)
    out = tm.encode(_image(data), payload, MODE="binary").convert("RGB")
    b = io.BytesIO()
    out.save(b, "PNG")
    return b.getvalue()


def decode(data: bytes, model_type: str = "Q", encoding: str = "BCH_SUPER") -> dict:
    s, present, _ = _tm(model_type, encoding).decode(_image(data), MODE="binary")
    return {"present": bool(present), "payload": s if present and s else None, "method": defaults.get("watermark.method"),
            "model_type": model_type, "encoding": encoding}
