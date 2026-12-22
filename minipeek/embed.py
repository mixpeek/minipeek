"""Embedders, named by the output part of a Mixpeek feature URI (mixpeek://<extractor>@<version>/<output>).

The open models Mixpeek serves run here unchanged (`pip install minipeek[models]`): the models' own ONNX exports on
onnxruntime, with no torch, natively on Apple Silicon and on x86. With torch and sentence-transformers installed
instead, MINIPEEK_EMBEDDINGS=torch runs them through those:

    Which output is which model's weights is data: contract/models.json (Mixpeek's model catalog) and contract/local.json
    (embed.onnx, embed.torch). An output Mixpeek embeds with a hosted model has a local stand-in there, and scores differ.
    How a family of model is encoded (role prefixes, fixed-length padding, how its text is normalized) is data too
    (embed.families), matched on the model's own name.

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

from . import defaults

def _table(key: str) -> dict:
    """A table of contract/local.json's embed section, with each alias pointing at the row it stands for."""
    rows = dict(defaults.get(f"embed.{key}") or {})
    for alias, of in (defaults.get("embed.stand_ins") or {}).items():
        if of in rows:
            rows[alias] = rows[of]
    return rows


# output -> (repo, model file(s), tokenizer file, max tokens)
ONNX = {k: (v["repo"], tuple(v["files"]), v["tokenizer"], v["max_tokens"]) for k, v in _table("onnx").items()}
# output -> (how it loads with torch: "st" a sentence-transformers model, "two_tower" an image and text model; its repo)
MODELS = {k: (v["loader"], v["repo"]) for k, v in _table("torch").items()}


def traits(name: str) -> dict:
    """How a family of model is encoded, matched on a model's own name (its repo, or its config's model_type): role
    prefixes Mixpeek puts on its text (a vector made without them doesn't line up with one made with them), a fixed
    padded length, how its tokenizer normalizes text, whether it has an image tower."""
    low = (name or "").lower()
    return next((f for f in defaults.get("embed.families") or [] if f["match"] in low), {})


# The local models come from Mixpeek's model catalog (contract/models.json, generated there from
# server/shared/inference/catalog/generated/models.json; Mixpeek's CI fails when this copy drifts). Each record names
# its ONNX export at a pinned revision, its tokenizer, and its encoding (prefixes, max tokens). The tables above stay
# as the fallback for anything the catalog doesn't fill yet.
REVISION: dict[str, str] = {}
PREFIX: dict[str, dict[str, str]] = {}  # output -> {"query": ..., "document": ...}
CATALOG_IDS: dict[str, str] = {}  # output or inference_name -> catalog model id
POOLING: dict[str, str] = {}  # output -> "cls" | "mean" | "model", from the catalog's io.encoding


def register(key: str, rt: dict) -> bool:
    """Make a catalog model runnable here under `key`, from its card's local runtime (registry.runtime): the ONNX
    export at its pinned revision, its tokenizer, pooling, prefixes and max tokens. False when the card lacks any of
    them. The registry path runs nothing: this only records where the files are and how Mixpeek encodes."""
    ref, files, tok = rt.get("onnx_ref") or "", rt.get("onnx_files") or [], rt.get("tokenizer")
    m = re.match(r"^hf://([^@]+)(?:@(.+))?$", ref)
    if not (m and files and tok and rt.get("pooling")):
        return False
    repo, rev = m.group(1), m.group(2)
    ONNX[key] = (repo, tuple(files), tok, int(rt.get("max_tokens") or 512))
    MODELS[key] = ("st", repo)
    if rev:
        REVISION[repo] = rev
    POOLING[key] = rt["pooling"]
    if rt.get("query_prefix") or rt.get("document_prefix"):
        PREFIX[key] = {"query": rt.get("query_prefix") or "", "document": rt.get("document_prefix") or ""}
    if rt.get("id"):
        CATALOG_IDS[key] = rt["id"]
    embedder.cache_clear()
    return True


def _load_catalog() -> None:
    path = os.path.join(os.path.dirname(__file__), "contract", "models.json")
    try:
        rows = json.load(open(path, encoding="utf-8")).get("models") or []
    except (OSError, ValueError):
        return
    for m in rows:
        o, e = m.get("onnx") or {}, m.get("encoding") or {}
        if not o.get("repo") or not o.get("files") or not o.get("tokenizer"):
            continue
        spec = (o["repo"], tuple(o["files"]), o["tokenizer"], int(e.get("max_tokens") or 512))
        if o.get("revision"):
            REVISION[o["repo"]] = o["revision"]
        for out in m.get("outputs") or []:
            ONNX[out] = spec
            CATALOG_IDS[out] = m["id"]
            if e.get("query_prefix") or e.get("document_prefix"):
                PREFIX[out] = {"query": e.get("query_prefix") or "", "document": e.get("document_prefix") or ""}
            if e.get("pooling"):
                POOLING[out] = e["pooling"]
        for name in m.get("inference_names") or []:
            RERANKERS[name] = spec
            CATALOG_IDS[name] = m["id"]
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


class PluginEmbedder:
    """Queries for a Python extractor's vectors, embedded by the function the extractor passed as query=."""

    def __init__(self, output: str, extractor: str, query):
        if query is None:
            raise ValueError(f"{extractor} says how to embed its documents and not a query, so {output} cannot be searched "
                             "by text or image. Pass query=fn(value, kind, output) to @extractor, or search by vector or document.")
        self.name, self._output, self._query = f"plugin:{extractor}/{output}", output, query

    def _all(self, values: list, kind: str) -> np.ndarray:
        return np.stack([np.asarray(self._query(v, kind, self._output), dtype=np.float32) for v in values])

    def text(self, texts: list[str], role: str = "document") -> np.ndarray:
        return self._all(texts, "text")

    def image(self, images: list[bytes]) -> np.ndarray:
        return self._all(images, "image")


class STEmbedder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self.name, self.model = model, SentenceTransformer(model)

    def text(self, texts: list[str], role: str = "document") -> np.ndarray:
        pre = traits(self.name).get("prefix")
        if pre:
            texts = [pre.get(role, pre["document"]) + t for t in texts]
        return _unit(np.asarray(self.model.encode(list(texts), normalize_embeddings=True)))

    def image(self, images: list[bytes]) -> np.ndarray:
        raise ValueError(f"{self.name} embeds text only")


class TwoTowerEmbedder:
    def __init__(self, model: str):
        from transformers import AutoModel, AutoProcessor

        self.name, self.model, self.proc = model, AutoModel.from_pretrained(model), AutoProcessor.from_pretrained(model)

    def text(self, texts: list[str], role: str = "document") -> np.ndarray:
        import torch

        # some families were trained on text padded to a fixed length; the rest pad to their batch
        fixed = traits(getattr(self.model.config, "model_type", "")).get("pad_to")
        kw = {"padding": "max_length", "max_length": fixed} if fixed else {"padding": True}
        with torch.no_grad():
            x = self.proc(text=list(texts), return_tensors="pt", truncation=True, **kw)
            return _unit(self.model.get_text_features(**x).numpy())

    def image(self, images: list[bytes]) -> np.ndarray:
        import torch
        from PIL import Image

        ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        with torch.no_grad():
            x = self.proc(images=ims, return_tensors="pt")
            return _unit(self.model.get_image_features(**x).numpy())


def _hub(repo: str, f: str) -> str:
    """A model file at the revision the catalog pins (any cached copy when offline and that revision isn't cached)."""
    if os.path.isdir(repo):  # a model trained here (minipeek train): its files are in a local folder
        return os.path.join(repo, f)
    from huggingface_hub import hf_hub_download

    rev = REVISION.get(repo)
    for kw in ({"revision": rev, "local_files_only": True}, {"local_files_only": True}, {"revision": rev}):
        if "revision" in kw and not rev:
            continue
        try:
            return hf_hub_download(repo, f, **kw)
        except Exception:
            if kw.get("local_files_only"):
                continue
            raise
    return hf_hub_download(repo, f)


EXTERNAL_DATA_SUFFIXES = ("_data", ".data")  # the names the ONNX exporters give a model's weights kept apart


# a model file at least this large holds its own weights; one exported with its weights apart is a graph of a few MB
EXTERNAL_GRAPH_MAX_BYTES = 64 << 20


def _external_data(repo: str, f: str, path: str) -> str | None:
    """The file holding an ONNX model's weights when its export keeps them apart (model.onnx_data), fetched beside the
    model; None when the model holds its own. A card lists the model file only, so a model exported this way loaded
    with no weights (nightly-picks, 12-22). The model file names its data file, so only a model that does is fetched
    for: an ordinary model costs no call."""
    if not f.endswith(".onnx") or os.path.isdir(repo) or os.path.getsize(path) >= EXTERNAL_GRAPH_MAX_BYTES:
        return None
    graph = open(path, "rb").read()
    base = os.path.basename(f)
    named = [x for x in EXTERNAL_DATA_SUFFIXES if (base + x).encode() in graph]
    for suffix in named:
        try:
            return _hub(repo, f + suffix)
        except Exception as e:  # noqa: BLE001 - say which file, rather than fail later inside onnxruntime
            raise RuntimeError(f"{repo} keeps {f}'s weights in {f + suffix}, which could not be fetched "
                               f"({type(e).__name__}: {str(e)[:200]})") from e
    return None


@lru_cache(maxsize=None)
def _session(path: str):
    from . import profile

    with profile.phase("model_load"):
        return _make_session(path)


def _make_session(path: str):
    import onnxruntime as ort

    o = ort.SessionOptions()
    # 4 by default: a laptop is shared with everything else on it; MINIPEEK_THREADS raises it for a machine of your own
    o.intra_op_num_threads = int(os.environ.get("MINIPEEK_THREADS") or min(4, os.cpu_count() or 1))
    o.inter_op_num_threads = 1
    o.enable_mem_pattern = False  # one input shape after another: no arena sized for the largest
    return ort.InferenceSession(_real_files(path), o, providers=["CPUExecutionProvider"])


def _real_files(path: str) -> str:
    """The model at a path whose external data sits beside it as a real file. The Hub cache keeps each file as a
    symlink into its blobs folder, and onnxruntime refuses external data (model.onnx_data) that resolves outside the
    model's folder ("External data path escapes model directory"), so a model exported with its weights apart could
    be picked and never load. The model and the files named after it are hard-linked (copied across filesystems) into
    a folder of their own under MINIPEEK_HOME; a model with no symlink is used where it is."""
    import hashlib
    import shutil
    from pathlib import Path

    p = Path(path)
    mine = [f for f in p.parent.iterdir() if f.name.startswith(p.name) and f.is_file()]
    if not any(f.is_symlink() for f in mine) or len(mine) < 2:
        return path
    d = Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek") / "cache" / "onnx" / \
        hashlib.sha256(str(p.parent.resolve() if not p.parent.is_symlink() else p.parent).encode()).hexdigest()[:20]
    d.mkdir(parents=True, exist_ok=True)
    for f in mine:
        dst, src = d / f.name, f.resolve()
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            continue
        tmp = d / f".{f.name}.{os.getpid()}.tmp"
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    return str(d / p.name)


class OnnxEmbedder:
    """A model's ONNX export on onnxruntime: tokenizers for text, Pillow for images, NumPy for the rest."""

    def __init__(self, output: str):
        from tokenizers import Tokenizer

        self.repo, files, tok, self.max_len = ONNX[output]
        self.output = output
        self.name = f"{self.repo} (onnx)"
        self.traits = traits(self.repo)
        self.two_tower = bool(self.traits.get("image"))
        self.files = [_hub(self.repo, f) for f in files]
        for f, path in zip(files, self.files):  # an export with its weights apart: the session reads them from beside the model
            _external_data(self.repo, f, path)
        spec = json.loads(open(_hub(self.repo, tok), encoding="utf-8").read())
        if self.traits.get("byte_fallback") and spec.get("model", {}).get("type") == "Unigram":
            spec["model"]["byte_fallback"] = True  # as the family's own tokenizer does for characters outside its vocab
        self.tok = Tokenizer.from_str(json.dumps(spec))
        if self.traits.get("pad_to"):  # trained on text padded to a fixed length
            pad = self.traits.get("pad_token") or "</s>"
            self.tok.enable_padding(length=self.max_len, pad_id=self.tok.token_to_id(pad) or 1, pad_token=pad)
        else:
            self.tok.enable_padding(pad_id=self.tok.token_to_id("<pad>") or self.tok.token_to_id("[PAD]") or 0)
        self.tok.enable_truncation(self.max_len)

    def text(self, texts: list[str], role: str = "document", batch: int = 32) -> np.ndarray:
        pre = PREFIX.get(self.output) or self.traits.get("prefix")
        if pre:
            texts = [pre.get(role, pre.get("document", "")) + t for t in texts]
        if self.traits.get("normalize_text") == "lower_nopunct":  # what the family's tokenizer does first: lowercase, no punctuation, single spaces
            import string

            texts = [re.sub(r"\s+", " ", t.lower().translate(str.maketrans("", "", string.punctuation))).strip() for t in texts]
        out = []
        sess = _session(self.files[0])
        names = {i.name for i in sess.get_inputs()}
        # batch texts of similar length together, so a batch isn't padded to its longest member
        order = sorted(range(len(texts)), key=lambda j: len(texts[j]))
        texts = [texts[j] for j in order]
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
            elif "pooler_output" in res and self.two_tower:
                v = res["pooler_output"]
            elif POOLING.get(self.output) == "cls":  # the first token's state, as some families' sentence-transformers config pools
                v = res["last_hidden_state"][:, 0]
            else:  # mean of the token states under the mask, as sentence-transformers pools
                h, m = res["last_hidden_state"], mask[..., None].astype(np.float32)
                v = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out.append(np.asarray(v, dtype=np.float32))
        if not out:
            return np.zeros((0, 1), np.float32)
        m = _unit(np.concatenate(out))
        res = np.empty_like(m)
        res[order] = m
        return res

    def image(self, images: list[bytes], batch: int = 16) -> np.ndarray:
        if not self.two_tower:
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


# inference_name -> (repo, model files, tokenizer, max tokens)
RERANKERS = {k: (v["repo"], tuple(v["files"]), v["tokenizer"], v["max_tokens"]) for k, v in (defaults.get("embed.rerankers") or {}).items()}
_load_catalog()


class OnnxReranker:
    """A cross-encoder on onnxruntime: (query, document) pairs in, a relevance score in 0..1 out (the logit through a
    sigmoid, as sentence-transformers' CrossEncoder.predict returns it for a one-label model). Scores are cached by
    content, so a tuning run scores each pair once."""

    def __init__(self, name: str):
        from tokenizers import Tokenizer

        if name not in RERANKERS:
            raise ValueError(f"no local reranker {name!r}; known: {', '.join(RERANKERS)}")
        self.repo, files, tok, self.max_len = RERANKERS[name]
        self.name = f"{self.repo} (onnx)"
        self.files = [_hub(self.repo, f) for f in files]
        for f, path in zip(files, self.files):
            _external_data(self.repo, f, path)
        self.tok = Tokenizer.from_file(_hub(self.repo, tok))
        self.tok.enable_truncation(self.max_len, strategy="only_second")
        self.tok.enable_padding(pad_id=self.tok.token_to_id("<pad>") or 1)
        self._cache: dict = {}

    def score(self, query: str, docs: list[str], batch: int = 16) -> list[float]:
        from . import profile

        keys = [hashlib.sha1(f"{query}\x00{d}".encode()).digest() for d in docs]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        profile.count("rerank_pairs", len(todo))
        profile.count("rerank_cache_hits", len(keys) - len(todo))
        sess = _session(self.files[0])
        for i in range(0, len(todo), batch):
            idx = todo[i: i + batch]
            enc = self.tok.encode_batch([(query, docs[j]) for j in idx])
            feed = {"input_ids": np.asarray([e.ids for e in enc], np.int64),
                    "attention_mask": np.asarray([e.attention_mask for e in enc], np.int64)}
            logits = sess.run(["logits"], feed)[0].reshape(-1)
            for j, z in zip(idx, logits):
                self._cache[keys[j]] = float(1.0 / (1.0 + np.exp(-z)))
        return [self._cache[k] for k in keys]


@lru_cache(maxsize=None)
def reranker(name: str) -> OnnxReranker:
    return OnnxReranker(name)


# Rerankers a manifest declares (an `extractors:` entry with source.huggingface and task: score): any Hub cross-encoder,
# run with sentence-transformers. `prompt` formats each pair before scoring, for instruction-aware rerankers such as
# the instruct ones: templates with {query}, {document} and {instruction}; the rerank stage's relevance_criteria fills
# {instruction}. Keyed by the inference name the rerank stage sends, <name>_<version>.
HF_RERANKERS: dict[str, dict] = {}
DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"


def register_reranker(name: str, repo: str, revision: str | None = None, max_tokens: int | None = None,
                      prompt: dict | None = None) -> None:
    """max_tokens None: the model's own length (its tokenizer's model_max_length), as an uploaded model trained at
    384 must run at 384 (training spec G20: forcing 512 changed long documents' scores)."""
    HF_RERANKERS[name] = {"repo": repo, "revision": revision, "max_tokens": int(max_tokens) if max_tokens else None,
                          "prompt": {"query": (prompt or {}).get("query") or "{query}",
                                     "document": (prompt or {}).get("document") or "{document}"}}
    hf_reranker.cache_clear()


class HFReranker:
    """A Hub cross-encoder through sentence-transformers' CrossEncoder: a relevance score in 0..1 per pair (the
    one-label logit through a sigmoid), the same numbers Mixpeek's sentence-transformers runner returns."""

    def __init__(self, spec: dict):
        from sentence_transformers import CrossEncoder

        self.spec = spec
        self.name = spec["repo"] + (f"@{spec['revision']}" if spec.get("revision") else "")
        kw = {"max_length": spec["max_tokens"]} if spec.get("max_tokens") else {}
        self.model = CrossEncoder(spec["repo"], revision=spec.get("revision"), **kw)
        self._cache: dict = {}

    def score(self, query: str, docs: list[str], batch: int = 16, instruction: str | None = None) -> list[float]:
        t = self.spec["prompt"]
        ins = (instruction or "").strip() or DEFAULT_INSTRUCTION
        q = t["query"].replace("{instruction}", ins).replace("{query}", query)
        ds = [t["document"].replace("{instruction}", ins).replace("{document}", d) for d in docs]
        keys = [hashlib.sha1(f"{q}\x00{d}".encode()).digest() for d in ds]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        if todo:
            out = self.model.predict([(q, ds[i]) for i in todo], batch_size=batch)
            for i, z in zip(todo, out):
                self._cache[keys[i]] = float(z)
        return [self._cache[k] for k in keys]


@lru_cache(maxsize=None)
def hf_reranker(name: str) -> HFReranker:
    return HFReranker(HF_RERANKERS[name])


def _onnx_ok() -> bool:
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
        return True
    except ImportError:
        return False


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
        self._db = None
        if not isinstance(inner, (HashEmbedder, PluginEmbedder)) and os.environ.get("MINIPEEK_EMBED_DISK", "1") != "0":
            self._open_disk()

    def _open_disk(self) -> None:
        """Vectors persist by content in <cache>/embeddings.sqlite, so a corpus is embedded once, not once per run."""
        import sqlite3
        from pathlib import Path

        d = Path(os.environ.get("MINIPEEK_CACHE") or Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek") / ".cache")
        d.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(d / "embeddings.sqlite"), timeout=30, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS v (model TEXT, k BLOB, vec BLOB, PRIMARY KEY (model, k))")
        self._db.commit()

    def _disk_get(self, keys: list[bytes]) -> dict:
        if self._db is None or not keys:
            return {}
        out = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i: i + 500]
            q = f"SELECT k, vec FROM v WHERE model = ? AND k IN ({','.join('?' * len(chunk))})"
            for k, vec in self._db.execute(q, [self.name, *chunk]):
                out[bytes(k)] = np.frombuffer(vec, dtype=np.float32)
        return out

    def _disk_put(self, items: list[tuple[bytes, np.ndarray]]) -> None:
        if self._db is None or not items:
            return
        self._db.executemany("INSERT OR IGNORE INTO v VALUES (?, ?, ?)",
                             [(self.name, k, np.ascontiguousarray(v, np.float32).tobytes()) for k, v in items])
        self._db.commit()

    def _get(self, keys: list[bytes], compute) -> np.ndarray:
        missing = [i for i, k in enumerate(keys) if k not in self._c]
        if missing and self._db is not None:
            found = self._disk_get([keys[i] for i in missing])
            for i in missing:
                if keys[i] in found:
                    v = found[keys[i]].copy()
                    v.flags.writeable = False
                    self._c[keys[i]] = v
                    self._bytes += v.nbytes
            missing = [i for i in missing if keys[i] not in found]
        self.hits += len(keys) - len(missing)
        self.misses += len(missing)
        from . import profile

        profile.count("embed_cache_hits", len(keys) - len(missing))
        if missing:
            profile.count("embeddings_computed", len(missing))
            vecs_all = []
            for j in range(0, len(missing), 256):  # in chunks, each saved as it's done: a long corpus survives a stop
                part = missing[j: j + 256]
                with profile.phase("embed"):
                    vecs = compute(part)
                self._disk_put([(keys[i], v) for i, v in zip(part, vecs)])
                vecs_all.extend(vecs)
            vecs = vecs_all
            for i, v in zip(missing, vecs):
                v = np.array(v, dtype=np.float32)
                v.flags.writeable = False
                self._c[keys[i]] = v
                self._bytes += v.nbytes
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

    def __getattr__(self, name):
        """What the cache does not wrap (an audio embedder's audio()) is the inner embedder's own: without this, an
        audio content query found no audio() and was refused as "neither a picture, a video or text"."""
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


def match_vector(doc: dict, output: str, match_field: str | None = None):
    """The vector a flat taxonomy scores a document by: the one stored for `output`, else, as Mixpeek does, the
    document's `match_field` text embedded with that model. None when it has neither."""
    v = (doc.get("_vectors") or {}).get(output)
    if v is not None or not match_field:
        return v
    from .filters import get

    text = get(doc, match_field)
    if isinstance(text, list):
        text = " ".join(str(x) for x in text if x is not None)
    if not isinstance(text, str) or not text.strip():
        return None
    return embedder(output).text([text], role="query")[0]


def local_model(output: str) -> dict:
    """The model minipeek runs for an output and the dimension it writes, read from the tables without loading it:
    the hashing embedder under MINIPEEK_EMBEDDINGS=hash or for an output no model serves, else the model
    contract/embeddings.json lists for the output. Audio, face and Python-extractor vectors are named by the embedder
    _embedder picks for them, in its order (their dimensions are None: only loading the model tells)."""
    output = output.rsplit("/", 1)[-1]
    if _is_audio_output(output):
        from .audio import model_for

        return {"model": model_for(output), "dimensions": None}
    from . import faces as _faces

    if output == defaults.get("outputs.face") or output in _faces.models():
        return {"model": _faces.embedder_name({"model": output}), "dimensions": None}
    if output not in MODELS:
        from . import plugins

        own = plugins.query_embedder(output)
        if own is not None:
            key = own[0]
            return {"model": "@".join(key) if isinstance(key, tuple) else str(key), "dimensions": None}
    if mode() == "hash" or output not in MODELS:
        return {"model": HashEmbedder.name, "dimensions": HASH_DIM}
    import json
    from pathlib import Path

    p = Path(__file__).parent / "contract" / "embeddings.json"
    known = (json.loads(p.read_text()).get("outputs") or {}).get(output) or {} if p.exists() else {}
    return {"model": known.get("model") or MODELS[output][1], "dimensions": known.get("dimensions")}


@lru_cache(maxsize=None)  # one model load per output: explore asks for it on every query
def embedder(output: str):
    """The embedder for a feature URI's output name (or a full URI), with its vectors cached by content."""
    return Cached(_embedder(output))


def _is_audio_output(output: str) -> bool:
    m = defaults.get("audio.output_match") or {}
    return bool(m) and output.startswith(m.get("prefix", "")) and m.get("contains", "") in output


def _embedder(output: str):
    output = output.rsplit("/", 1)[-1]
    if _is_audio_output(output):  # audio_fingerprint_extractor's vector
        from .audio import AudioTextEmbedder, model_for

        return AudioTextEmbedder(model_for(output))
    if output == defaults.get("outputs.face"):  # face_identity_extractor's vector: a query image's largest face
        from .faces import FaceEmbedder

        return FaceEmbedder()
    from . import faces as _faces

    if output in _faces.models():  # a face model a plugin record names: the same pair of files, on the query
        return _faces.FaceEmbedder(output)
    if output not in MODELS:  # a Python extractor's own vector: only that extractor knows its space
        from . import plugins

        own = plugins.query_embedder(output)
        if own is not None:
            return PluginEmbedder(output, *own)
    if mode() == "hash":  # the caller asked for the dependency-free embedder
        return HashEmbedder()
    if output not in MODELS:
        raise ValueError(f"no model serves {output!r}: name one minipeek knows (contract/embeddings.json), a plugin "
                         "record's own output, or set MINIPEEK_EMBEDDINGS=hash to use the hashing embedder on purpose")
    kind, model = MODELS[output]
    try:
        if kind != "hfimage" and (mode() == "onnx" or (mode() == "auto" and _onnx_ok())):
            return OnnxEmbedder(output)
        if kind == "hfimage":  # a declared Hub image model: its own image and text towers
            return TwoTowerEmbedder(model)
        return STEmbedder(model) if kind == "st" else TwoTowerEmbedder(model)
    except Exception as e:  # a missing or broken install: say which model and why, never swap in another embedder
        raise RuntimeError(f"{model} could not load ({type(e).__name__}: {str(e)[:200]}); install it (pip install "
                           "minipeek[models]) or set MINIPEEK_EMBEDDINGS=hash to use the hashing embedder on purpose") from e


def parse_uri(uri: str) -> tuple[str, str, str]:
    """mixpeek://text_extractor@v1/<output> -> (text_extractor, v1, <output>).

    The short form mixpeek://text_extractor@v1 names the extractor's own output, as Mixpeek resolves it to whatever
    model the collection embeds with; here that is the extractor's default output."""
    short = re.match(r"^mixpeek://([^@/]+)@([^/]+)$", uri or "")
    if short:
        from minipeek.extract import default_output

        out = default_output(short.group(1), short.group(2))
        if not out:
            raise ValueError(f"{uri!r} names no output, and {short.group(1)} has no single default one")
        return short.group(1), short.group(2), out
    m = re.match(r"^mixpeek://([^@/]+)@([^/]+)/(.+)$", uri or "")
    if not m:
        raise ValueError(f"not a feature URI: {uri!r} (want mixpeek://<extractor>@<version>/<output>)")
    from . import plugins

    plug = plugins.resolve(m.group(1), m.group(2))
    if plug and plug.get("kind") == "huggingface" and m.group(3) == plug["output"]:
        return m.group(1), m.group(2), plug["model"]  # Mixpeek names it <output>; here its vectors are kept by model
    return m.group(1), m.group(2), m.group(3)
