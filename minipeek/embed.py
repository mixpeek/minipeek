"""Embedders, named by the output part of a Mixpeek feature URI (mixpeek://<extractor>@<version>/<output>).

The open models Mixpeek serves run here unchanged when their libraries are installed (`pip install minipeek[models]`):

    multilingual_e5_large_instruct_v1  intfloat/multilingual-e5-large-instruct   text, 1024
    all_minilm_l6_v2_v1                sentence-transformers/all-MiniLM-L6-v2     text, 384
    google_siglip_base_v1              google/siglip-base-patch16-224             text and image, 768
    vertex_multimodal_embedding        a stand-in: SigLIP base (Vertex is a hosted model; scores differ)

MINIPEEK_EMBEDDINGS=hash (or no model libraries) uses a deterministic hashing embedder instead: fast and dependency
free, good for wiring tests, useless for judging quality. Every document records which embedder made its vectors
(`_internal.embedder`), so a result from the stand-in can never pass for the real model's.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import subprocess
from functools import lru_cache

import numpy as np

MODELS = {
    "multilingual_e5_large_instruct_v1": ("st", "intfloat/multilingual-e5-large-instruct"),
    "all_minilm_l6_v2_v1": ("st", "sentence-transformers/all-MiniLM-L6-v2"),
    "google_siglip_base_v1": ("siglip", "google/siglip-base-patch16-224"),
    "vertex_multimodal_embedding": ("siglip", "google/siglip-base-patch16-224"),
}
# Mixpeek prefixes e5 text by role: queries "query: ",
# indexed documents "passage: ". A vector made without the prefix doesn't line up with one made with it.
E5_PREFIX = {"query": "query: ", "document": "passage: "}
HASH_DIM = 256


def mode() -> str:
    return os.environ.get("MINIPEEK_EMBEDDINGS", "auto").lower()


def _unit(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype(np.float32)


class HashEmbedder:
    """Token hashing for text; an 8x8 grey thumbnail spread over the same space for images."""

    name = "hash"

    def text(self, texts: list[str], role: str = "document") -> np.ndarray:
        out = np.zeros((len(texts), HASH_DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = re.findall(r"[a-z0-9]+", (t or "").lower())
            for tok in toks + [a + "_" + b for a, b in zip(toks, toks[1:])]:
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % HASH_DIM] += 1.0 if (h >> 8) & 1 else -1.0
        return _unit(out)

    def image(self, images: list[bytes]) -> np.ndarray:
        out = np.zeros((len(images), HASH_DIM), dtype=np.float32)
        grids = _grey8x8_many(images)
        for i, px in enumerate(grids):
            out[i, : px.size] = px - px.mean()
        return _unit(out)


def _grey8x8_many(images: list[bytes]) -> list[np.ndarray]:
    """8x8 grey grids for many JPEGs in one ffmpeg call; anything else, one call each."""
    if len(images) > 1 and all(b[:2] == b"\xff\xd8" for b in images):
        try:
            p = subprocess.run(["ffmpeg", "-v", "error", "-f", "image2pipe", "-c:v", "mjpeg", "-i", "pipe:0", "-vf",
                                "scale=8:8", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], input=b"".join(images),
                               capture_output=True, timeout=300)
            if p.returncode == 0 and len(p.stdout) == 64 * len(images):
                return [np.frombuffer(p.stdout[i * 64:(i + 1) * 64], dtype=np.uint8).astype(np.float32) / 255.0
                        for i in range(len(images))]
        except (OSError, subprocess.TimeoutExpired):
            pass
    return [_grey8x8(b) for b in images]


def _grey8x8(data: bytes) -> np.ndarray:
    try:
        p = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-vf", "scale=8:8", "-f", "rawvideo", "-pix_fmt",
                            "gray", "pipe:1"], input=data, capture_output=True, timeout=60)
        if p.returncode == 0 and len(p.stdout) >= 64:
            return np.frombuffer(p.stdout[:64], dtype=np.uint8).astype(np.float32) / 255.0
    except (OSError, subprocess.TimeoutExpired):
        pass
    h = hashlib.sha256(data).digest() * 2
    return np.frombuffer(h[:64], dtype=np.uint8).astype(np.float32) / 255.0


class STEmbedder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self.name, self.model = model, SentenceTransformer(model)

    def text(self, texts: list[str], role: str = "document") -> np.ndarray:
        if "e5" in self.name:
            texts = [E5_PREFIX.get(role, "passage: ") + t for t in texts]
        return _unit(np.asarray(self.model.encode(list(texts), normalize_embeddings=True)))

    def image(self, images: list[bytes]) -> np.ndarray:
        raise ValueError(f"{self.name} embeds text only")


class SiglipEmbedder:
    def __init__(self, model: str):
        from transformers import AutoModel, AutoProcessor

        self.name, self.model, self.proc = model, AutoModel.from_pretrained(model), AutoProcessor.from_pretrained(model)

    def text(self, texts: list[str], role: str = "document") -> np.ndarray:
        import torch

        with torch.no_grad():
            x = self.proc(text=list(texts), padding="max_length", return_tensors="pt", truncation=True)
            return _unit(self.model.get_text_features(**x).numpy())

    def image(self, images: list[bytes]) -> np.ndarray:
        import torch
        from PIL import Image

        ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        with torch.no_grad():
            x = self.proc(images=ims, return_tensors="pt")
            return _unit(self.model.get_image_features(**x).numpy())


@lru_cache(maxsize=None)
def embedder(output: str):
    """The embedder for a feature URI's output name (or a full URI)."""
    output = output.rsplit("/", 1)[-1]
    if mode() == "hash" or output not in MODELS:
        return HashEmbedder()
    kind, model = MODELS[output]
    try:
        return STEmbedder(model) if kind == "st" else SiglipEmbedder(model)
    except Exception as e:  # a missing or broken model install (an old torch, a NumPy mismatch) must not stop a run
        if mode() == "auto":
            import warnings

            warnings.warn(f"minipeek: {model} could not load ({type(e).__name__}: {str(e)[:160]}); using the hash embedder. "
                          "Every document records which embedder made it.", stacklevel=2)
            return HashEmbedder()
        raise


def parse_uri(uri: str) -> tuple[str, str, str]:
    """mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1 -> (text_extractor, v1, multilingual_...)."""
    m = re.match(r"^mixpeek://([^@/]+)@([^/]+)/(.+)$", uri or "")
    if not m:
        raise ValueError(f"not a feature URI: {uri!r} (want mixpeek://<extractor>@<version>/<output>)")
    return m.group(1), m.group(2), m.group(3)
