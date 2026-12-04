"""Embedders, named by the output part of a Mixpeek feature URI (mixpeek://<extractor>@<version>/<output>).

The open models Mixpeek serves run here unchanged (`pip install minipeek[models]`): the models' own ONNX exports on
onnxruntime, with no torch, natively on Apple Silicon and on x86. With torch and sentence-transformers installed
instead, MINIPEEK_EMBEDDINGS=torch runs them through those:

    multilingual_e5_large_instruct_v1  intfloat/multilingual-e5-large-instruct   text, 1024
    all_minilm_l6_v2_v1                sentence-transformers/all-MiniLM-L6-v2     text, 384
    google_siglip_base_v1              google/siglip-base-patch16-224             text and image, 768
    vertex_multimodal_embedding        a stand-in: SigLIP base (Vertex is a hosted model; scores differ)
    gemini-embedding-2                 Gemini Embedding 2 itself, on Vertex AI (MINIPEEK_VERTEX_PROJECT): text, image,
                                       video and audio, 3072; the same vectors Mixpeek's multimodal_extractor@v2 makes

MINIPEEK_EMBED_CACHE_DIR keeps vectors on disk by content, so a hosted model embeds each input once across runs.

MINIPEEK_EMBEDDINGS=hash (or no model libraries) uses a deterministic hashing embedder instead: fast and dependency
free, good for wiring tests, useless for judging quality. Every document records which embedder made its vectors
(`_internal.embedder`), so a result from the stand-in can never pass for the real model's.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
from functools import lru_cache

import numpy as np

ONNX = {  # output -> (repo, model file(s), tokenizer file, max tokens)
    "multilingual_e5_large_instruct_v1": ("intfloat/multilingual-e5-large-instruct", ("onnx/model.onnx", "onnx/model.onnx_data"),
                                          "onnx/tokenizer.json", 512),
    "all_minilm_l6_v2_v1": ("sentence-transformers/all-MiniLM-L6-v2", ("onnx/model.onnx",), "tokenizer.json", 256),
    "google_siglip_base_v1": ("Xenova/siglip-base-patch16-224", ("onnx/text_model.onnx", "onnx/vision_model.onnx"),
                              "tokenizer.json", 64),
}
ONNX["vertex_multimodal_embedding"] = ONNX["google_siglip_base_v1"]
MODELS = {
    "multilingual_e5_large_instruct_v1": ("st", "intfloat/multilingual-e5-large-instruct"),
    "all_minilm_l6_v2_v1": ("st", "sentence-transformers/all-MiniLM-L6-v2"),
    "google_siglip_base_v1": ("siglip", "google/siglip-base-patch16-224"),
    "vertex_multimodal_embedding": ("siglip", "google/siglip-base-patch16-224"),
    "gemini-embedding-2": ("vertex", "gemini-embedding-2"),
}
# Gemini Embedding 2 takes no taskType: the task is a text prefix, the one Mixpeek's producers share
# (server/shared/inference/gemini_embedding_task.py). Media parts go unprefixed.
GEMINI_PREFIX = {"query": "Represent this query for retrieving relevant documents: ",
                 "document": "Represent this document for retrieval: "}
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


def _hub(repo: str, f: str) -> str:
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, f, local_files_only=True)
    except Exception:
        return hf_hub_download(repo, f)


@lru_cache(maxsize=None)
def _session(path: str):
    import onnxruntime as ort

    o = ort.SessionOptions()
    o.intra_op_num_threads = int(os.environ.get("MINIPEEK_THREADS") or min(4, os.cpu_count() or 1))
    o.inter_op_num_threads = 1
    o.enable_mem_pattern = False  # one input shape after another: no arena sized for the largest
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


class OnnxEmbedder:
    """A model's ONNX export on onnxruntime: tokenizers for text, Pillow for images, NumPy for the rest."""

    def __init__(self, output: str):
        from tokenizers import Tokenizer

        self.repo, files, tok, self.max_len = ONNX[output]
        self.name = f"{self.repo} (onnx)"
        self.siglip = "siglip" in self.repo
        self.files = [_hub(self.repo, f) for f in files]
        spec = json.loads(open(_hub(self.repo, tok), encoding="utf-8").read())
        if self.siglip and spec.get("model", {}).get("type") == "Unigram":
            spec["model"]["byte_fallback"] = True  # as SigLIP's SentencePiece model does for characters outside its vocab
        self.tok = Tokenizer.from_str(json.dumps(spec))
        if self.siglip:  # SigLIP was trained on text padded to 64 tokens
            self.tok.enable_padding(length=self.max_len, pad_id=self.tok.token_to_id("</s>") or 1, pad_token="</s>")
        else:
            self.tok.enable_padding(pad_id=self.tok.token_to_id("<pad>") or self.tok.token_to_id("[PAD]") or 0)
        self.tok.enable_truncation(self.max_len)

    def text(self, texts: list[str], role: str = "document", batch: int = 32) -> np.ndarray:
        if "e5" in self.repo:
            texts = [E5_PREFIX.get(role, "passage: ") + t for t in texts]
        if self.siglip:  # what SiglipTokenizer does before tokenizing: lowercase, no punctuation, single spaces
            import string

            texts = [re.sub(r"\s+", " ", t.lower().translate(str.maketrans("", "", string.punctuation))).strip() for t in texts]
        out = []
        sess = _session(self.files[0])
        names = {i.name for i in sess.get_inputs()}
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(list(texts[i: i + batch]))
            ids = np.asarray([e.ids for e in enc], dtype=np.int64)
            mask = np.asarray([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids}
            if "attention_mask" in names:
                feed["attention_mask"] = mask
            if "token_type_ids" in names:
                feed["token_type_ids"] = np.zeros_like(ids)
            res = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feed)))
            if "sentence_embedding" in res:
                v = res["sentence_embedding"]
            elif "pooler_output" in res and self.siglip:
                v = res["pooler_output"]
            else:  # mean of the token states under the mask, as sentence-transformers pools
                h, m = res["last_hidden_state"], mask[..., None].astype(np.float32)
                v = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out.append(np.asarray(v, dtype=np.float32))
        return _unit(np.concatenate(out)) if out else np.zeros((0, 1), np.float32)

    def image(self, images: list[bytes], batch: int = 16) -> np.ndarray:
        if not self.siglip:
            raise ValueError(f"{self.repo} embeds text only")
        from PIL import Image

        sess = _session(self.files[1])
        out = []
        for i in range(0, len(images), batch):
            px = []
            for b in images[i: i + batch]:
                im = Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224), Image.BICUBIC)
                a = np.asarray(im, dtype=np.float32) / 255.0
                px.append(((a - 0.5) / 0.5).transpose(2, 0, 1))
            out.append(sess.run(["pooler_output"], {"pixel_values": np.stack(px).astype(np.float32)})[0])
        return _unit(np.concatenate(out))


def _onnx_ok() -> bool:
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
        return True
    except ImportError:
        return False


class VertexEmbedder:
    """Gemini Embedding 2 on Vertex AI, one embedContent call per input. A file goes inline (up to 18 MB) with its
    type read from its first bytes."""

    def __init__(self, model: str):
        from . import llm

        self.name, self.model = model, model
        llm.vertex_url(model, "embedContent")  # fails now, with the reason, when no project is set

    def _one(self, parts: list[dict]) -> list[float]:
        from . import llm

        r = llm._post(llm.vertex_url(self.model, "embedContent"), {"content": {"parts": parts}},
                      {"Authorization": "Bearer " + llm.vertex_token()})
        llm._count(self.model, {"promptTokenCount": (r.get("usageMetadata") or {}).get("promptTokenCount")})
        return r["embedding"]["values"]

    def text(self, texts: list[str], role: str = "document") -> np.ndarray:
        pre = GEMINI_PREFIX.get(role, "")
        return _unit(np.asarray([self._one([{"text": pre + t}]) for t in texts], dtype=np.float32))

    def media(self, items: list[bytes]) -> np.ndarray:
        import base64

        from . import media

        out = []
        for data in items:
            mime = media.sniff_mime(data)
            if not mime:
                raise ValueError("gemini-embedding-2: not a media file minipeek recognises (image, video or audio)")
            if len(data) > 18_000_000:
                raise ValueError(f"gemini-embedding-2: a {mime} input is {len(data) // 1_000_000} MB; inline is capped at 18 MB")
            out.append(self._one([{"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}}]))
        return _unit(np.asarray(out, dtype=np.float32))

    image = media


class Cached:
    """Any embedder, with vectors kept by content: the same text (in the same role) or the same image bytes is
    embedded once per process, however many namespaces, variants or tuning candidates ask for it. Misses in one call
    are embedded as one batch. Bounded by MINIPEEK_EMBED_CACHE_MB (default 256), oldest out first."""

    def __init__(self, inner):
        from collections import OrderedDict

        self.inner, self.name = inner, inner.name
        self._c: OrderedDict = OrderedDict()
        self._bytes = 0
        self._cap = int(float(os.environ.get("MINIPEEK_EMBED_CACHE_MB") or 256) * (1 << 20))
        self.hits = self.misses = 0
        d = os.environ.get("MINIPEEK_EMBED_CACHE_DIR")
        self._dir = None
        if d:
            from pathlib import Path

            self._dir = Path(d).expanduser() / re.sub(r"[^\w.-]", "_", self.name)
            self._dir.mkdir(parents=True, exist_ok=True)

    def _disk(self, k: bytes):
        if self._dir is None or k in self._c:
            return
        f = self._dir / (k.hex() + ".npy")
        if f.exists():
            v = np.load(f)
            v.flags.writeable = False
            self._c[k] = v
            self._bytes += v.nbytes

    def _get(self, keys: list[bytes], compute) -> np.ndarray:
        for k in keys:
            self._disk(k)
        missing = [i for i, k in enumerate(keys) if k not in self._c]
        self.hits += len(keys) - len(missing)
        self.misses += len(missing)
        if missing:
            vecs = compute(missing)
            for i, v in zip(missing, vecs):
                v = np.array(v, dtype=np.float32)
                v.flags.writeable = False
                self._c[keys[i]] = v
                self._bytes += v.nbytes
                if self._dir is not None:
                    np.save(self._dir / (keys[i].hex() + ".npy"), v)
            while self._bytes > self._cap and self._c:
                _, old = self._c.popitem(last=False)
                self._bytes -= old.nbytes
        out = []
        for k in keys:
            v = self._c.get(k)
            if v is None:  # evicted inside this call: recompute alone
                v = np.asarray(compute([keys.index(k)]))[0]
            else:
                self._c.move_to_end(k)
            out.append(v)
        return np.stack(out) if out else np.zeros((0, 1), np.float32)

    def text(self, texts: list[str], role: str = "document") -> np.ndarray:
        texts = [str(t) for t in texts]
        keys = [hashlib.sha1(f"t|{role}|{t}".encode()).digest() for t in texts]
        return self._get(keys, lambda idx: self.inner.text([texts[i] for i in idx], role=role))

    def image(self, images: list[bytes]) -> np.ndarray:
        keys = [b"i" + hashlib.sha1(b).digest() for b in images]
        return self._get(keys, lambda idx: self.inner.image([images[i] for i in idx]))

    def media(self, items: list[bytes]) -> np.ndarray:
        """A whole file (image, video or audio) as one vector, for an embedder that reads files natively."""
        if not hasattr(self.inner, "media"):
            raise AttributeError(f"{self.name} does not embed whole media files")
        keys = [b"m" + hashlib.sha1(b).digest() for b in items]
        return self._get(keys, lambda idx: self.inner.media([items[i] for i in idx]))

    @property
    def native_media(self) -> bool:
        return hasattr(self.inner, "media")


@lru_cache(maxsize=None)
def embedder(output: str):
    """The embedder for a feature URI's output name (or a full URI), with its vectors cached by content."""
    return Cached(_embedder(output))


def _embedder(output: str):
    output = output.rsplit("/", 1)[-1]
    if mode() == "hash" or output not in MODELS:
        return HashEmbedder()
    kind, model = MODELS[output]
    if kind == "vertex":
        return VertexEmbedder(model)  # a hosted model has no stand-in: a missing project is an error, never hash vectors
    try:
        if mode() == "onnx" or (mode() == "auto" and _onnx_ok()):
            return OnnxEmbedder(output)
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
