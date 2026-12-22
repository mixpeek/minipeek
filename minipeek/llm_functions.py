"""llm_function: an extractor defined by a prompt, the keys it reads and an output schema.

    feature_extractor:
      feature_extractor_name: llm_function
      parameters:
        prompt: "What kind of hook opens this ad? Said: {transcription} Shown: {ocr_text}"
        reads: [transcription, ocr_text]          # "video" sends the piece's clip, "image" its picture
        output_schema: {type: object, properties: {hook_type: {type: string, enum: [...]}}, required: [hook_type]}

One document per input document, holding the output schema's fields. Text keys are put into the prompt by name;
"video" and "image" send the piece's own clip or picture. The document keeps the input's place on the video
(source_video_url, start_time, end_time, and its clip), so a list of spans it writes can be cut into pieces next.

Mixpeek's equivalent is llm_enrich in a retriever_transform collection: it reads a document's fields and writes the
model's structured answer back.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from . import llm, media
from .plugins import extractor

# Answers are kept, so a run made again gives the same pieces where a model would otherwise be asked again and could
# answer differently. An answer is filed under what was asked and of what: the model, the prompt, the schema, and the
# piece (its source file's own bytes and its span), never a path, so a file of answers made on one machine serves
# another machine that holds the same media.
#   <MINIPEEK_HOME>/llm-answers.json   read and written by every run
#   MINIPEEK_LLM_ANSWERS=FILE          answers read first (a file shipped with a manifest); never written
#   MINIPEEK_LLM_FRESH=1               ask again, whatever is on file (the new answers are still kept in the home)


@lru_cache(maxsize=4096)
def _file_id(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def answer_key(row: dict, params: dict, prompt: str) -> str | None:
    """Where this piece's answer is filed, or None when the piece has no source file to name it by."""
    root = row.get("source_video_url") or row.get("video") or row.get("thumbnail_url")
    if not root or str(root).startswith("http"):
        return None
    try:
        fid = _file_id(str(media.local_path(root)))
    except OSError:
        return None
    span = [None if row.get(k) is None else round(float(row[k]), 3) for k in ("start_time", "end_time")]
    return hashlib.sha256(json.dumps([params.get("model"), prompt, params.get("output_schema"), sorted(params.get("reads") or []), fid, span],
                                     sort_keys=True, default=str).encode()).hexdigest()[:32]


def _home_file() -> Path:
    return Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek") / "llm-answers.json"


def _read(path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def kept_answer(key: str | None):
    if key is None or os.environ.get("MINIPEEK_LLM_FRESH"):
        return None
    shipped = os.environ.get("MINIPEEK_LLM_ANSWERS")
    for src in ([shipped] if shipped else []) + [_home_file()]:
        got = _read(src).get(key)
        if got is not None:
            return got
    return None


def keep_answer(key: str | None, answer) -> None:
    if key is None:
        return
    f = _home_file()
    all_ = _read(f)
    all_[key] = answer
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(all_))
    os.replace(tmp, f)


class _Keys(dict):
    def __missing__(self, k):
        return ""


def _video(row):
    return row.get("video_segment_url") or row.get("video") or row.get("source_video_url")


def _fits(schema, parsed, raw) -> None:
    """Raise unless the reply meets the declared output_schema in full (an object of the promised shape, its required
    fields present, each of its type). No schema: any reply is the answer."""
    if not schema:
        return
    import jsonschema

    if not isinstance(parsed, dict):
        raise ValueError(f"llm_function: the model's reply is not a JSON object, so it does not fit the declared "
                         f"output_schema: {str(raw)[:200]!r}")
    try:
        jsonschema.Draft7Validator(schema).validate(parsed)
    except jsonschema.ValidationError as e:
        at = "/".join(str(p) for p in e.absolute_path) or "the reply"
        raise ValueError(f"llm_function: the model's reply does not fit the declared output_schema at {at}: "
                         f"{e.message[:200]}") from None
    except jsonschema.SchemaError as e:
        raise ValueError(f"llm_function: the declared output_schema is not a valid JSON Schema: {e.message[:200]}") from None


@extractor("llm_function", "v1", description="A prompt, the keys it reads and an output schema")
def llm_function(row, params, ctx):
    reads = list(params.get("reads") or [])
    values = _Keys({k: row.get(k) for k in reads if k not in ("video", "image")})
    prompt = str(params["prompt"]).format_map(values)
    video = str(media.local_path(_video(row))) if "video" in reads and _video(row) else None
    images = [media.read_bytes(row["thumbnail_url"])] if "image" in reads and row.get("thumbnail_url") else None
    key = answer_key(row, params, prompt)
    schema = params.get("output_schema")
    kept = kept_answer(key)
    if kept is not None:
        raw, parsed = None, kept
        _fits(schema, parsed, parsed)  # an answer kept before this check, or shipped from elsewhere, meets it too
    else:
        raw, parsed = llm.generate(prompt, video=video, images=images, schema=schema, model=params.get("model"),
                                   temperature=float(params.get("temperature", 0)))
        _fits(schema, parsed, raw)
        if isinstance(parsed, dict):
            keep_answer(key, parsed)
    doc = dict(parsed) if isinstance(parsed, dict) else {"answer": raw}
    root = row.get("source_video_url") or row.get("video")
    if root:
        doc.setdefault("source_video_url", str(media.local_path(root)) if not str(root).startswith("http") else root)
    for k in ("start_time", "end_time", "video_segment_url", "thumbnail_url"):
        if row.get(k) is not None:
            doc.setdefault(k, row[k])
    if row.get("video") and not row.get("video_segment_url"):
        doc.setdefault("video_segment_url", str(media.local_path(row["video"])))
    return [doc]
