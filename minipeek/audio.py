"""audio_fingerprint_extractor, as Mixpeek's (engine/extractors/audio_fingerprint_extractor/v1): an audio and text model
embeds the audio in overlapping segments, one document per segment with segment_index, start_time_sec, end_time_sec, duration_sec,
total_duration_sec, sample_rate, audio_source_type and embedding_model; the vector's index is named from the model
(<org>/<name> -> <org>__<name>; which model is Cloud's default is data: contract/local.json, audio).

Parameters as Cloud's: segment_duration_sec (5.0), segment_hop_sec (2.5), sample_rate (48000),
normalize_embeddings, max_audio_length_sec (120). Beyond Cloud's (docs/PARITY.md):
    model            the model's repo (any of audio.known)
    <fingerprint>    true: the fingerprint program over the whole track, on segment 0 as [uint32]
    chroma_cens      true: CENS chroma (22050 Hz, hop 2048), on segment 0 as chroma_cens [12][T]
The fingerprint parameter and field are named after the fingerprint program (audio.fingerprint).

The audio_match stage scores candidates against a query clip per object, as a customer's evaluation did
(12-10): the embedding method = the best window-pair cosine, the fingerprint method = the best-offset bit agreement, chroma = the
best of 12 key shifts and time offsets of mean diagonal similarity.
"""
from __future__ import annotations

from . import defaults

import subprocess
from functools import lru_cache

import numpy as np

EXTRACTOR = "audio_fingerprint_extractor"
DEFAULT_MODEL = defaults.get("audio.default_model")
METHODS = defaults.get("audio.methods")          # audio_match's method names, by what each is
FINGERPRINT = defaults.get("audio.fingerprint")  # the fingerprint program, and the field and parameter named after it


class AudioError(ValueError):
    pass


KNOWN = tuple(defaults.get("audio.known"))
_BY_OUTPUT: dict[str, str] = {}
# Where a model's weights load from here, when its own name is not a repo transformers can load (Mixpeek's default
# runs an original checkpoint through its own library; its transformers port is published under another name). The
# index keeps the model's own name.
WEIGHTS = dict(defaults.get("audio.weights"))


def output_name(model: str | None) -> str:
    m = model or DEFAULT_MODEL
    out = m.replace("/", "__").replace("-", "_").replace(".", "_")
    if "/" in m:  # a vector's own name maps to nothing new
        _BY_OUTPUT[out] = m
    return out


def model_for(output: str) -> str:
    """The model repo an index name came from (<org>__<name> -> <org>/<name>)."""
    for m in KNOWN:
        output_name(m)
    return _BY_OUTPUT.get(output) or output.replace("__", "/", 1)


@lru_cache(maxsize=4)
def _model(model: str):
    import torch
    from transformers import AutoModel, AutoProcessor

    torch.set_num_threads(4)
    repo = WEIGHTS.get(model, model)
    rev = (defaults.get("audio.revisions") or {}).get(repo)  # the commit these weights are pinned to, where data pins one
    return AutoModel.from_pretrained(repo, revision=rev).eval(), AutoProcessor.from_pretrained(repo, revision=rev)


def load(path: str, sr: int, max_sec: float | None = None, offset: float = 0.0) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=sr, mono=True, duration=max_sec, offset=offset)
    return y


def windows(y: np.ndarray, sr: int, seg: float, hop: float) -> list[tuple[float, np.ndarray]]:
    L, H = int(sr * seg), int(sr * hop)
    starts = list(range(0, max(1, len(y) - L + 1), H))
    return [(s / sr, y[s: s + L]) for s in starts] or [(0.0, y)]


def embed_windows(segs: list[np.ndarray], model: str, sr: int = 48000, normalize: bool = True) -> np.ndarray:
    import torch

    mdl, proc = _model(model)
    out = []
    for i in range(0, len(segs), 16):
        with torch.no_grad():
            e = mdl.get_audio_features(**proc(audio=segs[i: i + 16], sampling_rate=sr, return_tensors="pt"))
        if not torch.is_tensor(e):
            e = getattr(e, "pooler_output", e[0])
        out.append(e.numpy())
    E = np.concatenate(out).astype(np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True) if normalize else E


def fingerprint(path: str) -> list[int]:
    r = subprocess.run([FINGERPRINT["program"], *FINGERPRINT["args"], path], capture_output=True, text=True)
    line = next((x for x in r.stdout.splitlines() if x.startswith("FINGERPRINT=")), None)
    if line is None:
        raise AudioError(f"{FINGERPRINT['program']} found no fingerprint: {r.stderr.strip()[:160]}")
    return [int(x) for x in line[12:].split(",") if x]


def chroma_cens(path: str) -> np.ndarray:
    import librosa

    y, sr = librosa.load(path, sr=22050, mono=True)
    return librosa.feature.chroma_cens(y=y, sr=sr, hop_length=2048)


def segments(path: str, p: dict, source_type: str = "audio", start: float = 0.0, end: float | None = None) -> list[dict]:
    """The documents' fields for one audio file, or its [start, end) span, each with its vector under _vector. Window
    times are on the file's clock."""
    sr = int(p.get("sample_rate", 48000))
    seg, hop = float(p.get("segment_duration_sec", 5.0)), float(p.get("segment_hop_sec", 2.5))
    model = p.get("model") or DEFAULT_MODEL
    if "/" not in model:  # a plugin record names the vector, not the weights: the weights that vector's name stands for
        model = model_for(model)
    cap = float(p.get("max_audio_length_sec", 120.0)) or None
    span = (end - start) if end is not None else None
    y = load(path, sr, min(x for x in (cap, span) if x is not None) if (cap or span) else None, offset=start)
    total = len(y) / sr
    ws = windows(y, sr, seg, hop)
    E = embed_windows([w for _, w in ws], model, sr, p.get("normalize_embeddings", True) is not False)
    out = []
    for i, ((t0, w), v) in enumerate(zip(ws, E)):
        out.append({"segment_index": i, "start_time_sec": round(start + t0, 3), "end_time_sec": round(start + t0 + len(w) / sr, 3),
                    "duration_sec": len(w) / sr, "total_duration_sec": total, "sample_rate": sr,
                    "audio_source_type": source_type, "embedding_model": model, "_vector": v})
    if p.get(FINGERPRINT["field"]):
        out[0][FINGERPRINT["field"]] = fingerprint(path)
    if p.get("chroma_cens"):
        out[0]["chroma_cens"] = chroma_cens(path).tolist()
    return out


# ---- scoring a query clip against an object's stored features ----------------------------------------------------

_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def fp_score(q, c) -> float:
    q, c = np.asarray(q, dtype=np.uint32), np.asarray(c, dtype=np.uint32)
    n, best = len(q), 0.0
    if n == 0 or len(c) < n:
        return 0.0
    for off in range(0, len(c) - n + 1):
        x = np.bitwise_xor(q, c[off: off + n]).view(np.uint8)
        best = max(best, 1 - _POP[x].reshape(-1, 4).sum(1).mean() / 32)
    return float(best)


def chroma_score(q, c) -> float:
    q, c = np.asarray(q, dtype=np.float64), np.asarray(c, dtype=np.float64)
    best, n = -1.0, q.shape[1]
    qn = q / (np.linalg.norm(q, axis=0, keepdims=True) + 1e-9)
    cn = c / (np.linalg.norm(c, axis=0, keepdims=True) + 1e-9)
    T = cn.shape[1]
    if T < n:
        return best
    for k in range(12):
        sim = np.roll(qn, k, axis=0).T @ cn
        d = np.array([np.trace(sim[:, o: o + n]) / n for o in range(0, T - n + 1, 2)])
        best = max(best, float(d.max()))
    return best


def window_score(q: np.ndarray, c: np.ndarray) -> float:
    return float((np.asarray(q) @ np.asarray(c).T).max())


class AudioTextEmbedder:
    """The query side of feature_search: a clip's first segment as its vector, and the text tower for text."""

    def __init__(self, model: str):
        self.model, self.name = model, model

    def audio(self, paths: list[str]) -> np.ndarray:
        return np.stack([embed_windows([windows(load(p, 48000), 48000, 5.0, 2.5)[0][1]], self.model)[0] for p in paths])

    def text(self, texts, role: str = "document") -> np.ndarray:
        import torch

        mdl, proc = _model(self.model)
        with torch.no_grad():
            e = mdl.get_text_features(**proc(text=list(texts), return_tensors="pt", padding=True))
        if not torch.is_tensor(e):
            e = getattr(e, "pooler_output", e[0])
        e = e.numpy()
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    def image(self, images):
        raise AudioError("audio_fingerprint_extractor searches by audio or text, not by an image")
