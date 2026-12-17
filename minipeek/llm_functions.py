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

from . import llm, media
from .plugins import extractor


class _Keys(dict):
    def __missing__(self, k):
        return ""


def _video(row):
    return row.get("video_segment_url") or row.get("video") or row.get("source_video_url")


@extractor("llm_function", "v1", description="A prompt, the keys it reads and an output schema")
def llm_function(row, params, ctx):
    reads = list(params.get("reads") or [])
    values = _Keys({k: row.get(k) for k in reads if k not in ("video", "image")})
    prompt = str(params["prompt"]).format_map(values)
    video = str(media.local_path(_video(row))) if "video" in reads and _video(row) else None
    images = [media.read_bytes(row["thumbnail_url"])] if "image" in reads and row.get("thumbnail_url") else None
    raw, parsed = llm.generate(prompt, video=video, images=images, schema=params.get("output_schema"), model=params.get("model"),
                               temperature=float(params.get("temperature", 0)))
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
