"""Search cards for the model registry: one flat record per model, feature extractor and stage.

The marketplace listing ``mixpeek-models`` (namespace ``mixpeek-operations``,
retriever ``model_registry_search``) answers an agent's "which model or stage
fits this goal" with BM25 over each card's ``search_text`` and filters on its
flat fields. No model runs anywhere on that path: this module is plain string
work over the catalog, so the same input always gives the same card.

Moved here from minipeek's ``registry/marketplace/catalog.py`` (12-08) so the
derivation has one home. ``build.py`` writes each model's card into
``generated/models.json``; ``GET /v1/discovery/models?view=card`` and
``GET /v1/discovery/stages?view=card`` serve them flat, which is the shape an
``http_api`` bucket sync maps (it reads an item's top-level fields only).

Each card also says how to use its subject (``use``: the smallest manifest or retriever snippet, as compact JSON,
built by card_use.py from what the validators accept) and whether minipeek runs it (``local``: yes, stand_in,
needs_key or no, from minipeek_local.json and the ONNX rule minipeek's contract/models.json is written by).
Extractor cards come from the extractor registry's definitions (card_use.extractor_cards; discovery's
GET /v1/discovery/extractors carries them flat on each item).

The words below were chosen on minipeek's eval set (registry/evals.json in
github.com/mixpeek/minipeek): plain words for size and licence, and for each
stage's job (``STAGE_WORDS``). Change them there first, against the scores.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

# Pairings the catalog states in words (a card's best_at or worst_at names the
# partner), each way round. Models wired into one extractor pair too; those come
# from mixpeek_wiring.
STATED: tuple[tuple[str, str, str], ...] = (
    ("model:multilingual-e5-large-instruct", "stage:feature_search", "exact keyword, id and number matches: pair E5 with BM25 (a lexical feature_search)"),
    ("model:clap-htsat-tiny", "model:whisper-large-v3-turbo", "speech content: use whisper + E5 beside CLAP"),
    ("model:clap-htsat-tiny", "model:whisper-1", "speech content: use whisper + E5 beside CLAP"),
    ("model:clap-htsat-tiny", "model:multilingual-e5-large-instruct", "speech content: use whisper + E5 beside CLAP"),
    ("model:grounding-dino-tiny", "model:siglip-base-patch16-224", "crop a photo to its logos, then score the crops with SigLIP base"),
    ("model:grounding-dino-tiny", "model:clip-vit-large-patch14", "crop a photo to its logos, then score the crops with CLIP L/14"),
    ("model:gemini-3-5-flash-lite", "stage:llm_enrich", "the default LLM of llm_enrich"),
    ("model:gemini-3-5-flash-lite", "stage:llm_filter", "the default LLM of llm_filter"),
    ("model:gemini-3-5-flash-lite", "stage:summarize", "the default LLM of summarize"),
    ("model:gpt-4o-mini", "stage:query_expand", "query_expand's default expansion model"),
    ("model:claude-sonnet-4-5", "stage:agentic_enrich", "agentic_enrich's default model"),
    ("model:typesafe-jev", "stage:rerank", "yes/no relevance probabilities for rerank"),
    ("model:typesafe-jev", "stage:classify", "label probabilities for classify"),
    ("model:bge-reranker-v2-m3", "stage:rerank", "the cross-encoder the rerank stage runs"),
    ("model:colbertv2-0", "stage:maxsim_rerank", "late-interaction MaxSim over its per-token vectors"),
    ("model:colqwen2-v1-0-merged", "stage:maxsim_rerank", "late-interaction MaxSim over its page vectors"),
)

# An extractor that can run any of its models on a page: its models are not a pairing.
BROAD = frozenset({"web_scraper@v1"})

MOD_WORDS = {
    "text": "text texts words sentences documents",
    "image": "image images photo photos picture pictures visual",
    "video": "video videos clips footage frames",
    "audio": "audio audios sound sounds speech podcast music",
    "document": "document documents pdf pdfs pages",
    "vector": "vector vectors embedding embeddings",
    "structured": "structured json fields",
}
CAT_WORDS = {
    "embedding": "embedding embedder embed vectors similarity search retrieval",
    "detection": "detection detector detect locate objects boxes bounding",
    "segmentation": "segmentation segment masks pixel outlines",
    "generation": "generation llm vlm generate language model chat write fields answer questions",
    "video_qa": "video question answering qa understand what happens",
    "classification": "classification classifier classify labels tags moderation safety screening flag",
    "face": "face faces identity recognition people match",
    "transcription": "transcription transcribe speech to text asr spoken words",
    "reranking": "reranking reranker rerank cross-encoder precision",
}
STATUS_WORDS = {
    "served": "served on mixpeek self-hosted open weights",
    "plugin": "plugin on mixpeek self-hosted open weights",
    "api": "provider api hosted",
    "not_runnable": "not runnable on mixpeek today",
}

# What each stage does, in the words a caller uses. The discovery API gives a
# stage one terse line, so a question phrased as the job ("one hit per
# product", "per day", "second pass") found nothing to match.
STAGE_WORDS = {
    "api_call": "call an external http rest api webhook for each result and attach the response",
    "cross_compare": "compare match each result against a reference set of protected assets copyright infringement lookalikes",
    "json_transform": "reshape rename drop flatten fields template response format output shape smaller record",
    "rag_prepare": "prepare context for an llm prompt token budget chunk truncate pack documents",
    "external_reverse_image": "reverse image search on the web where else does this picture appear google lens",
    "sql_lookup": "join each result with rows from a sql database postgres clickhouse table lookup prices inventory",
    "traverse_edge": "follow relationships links edges between objects graph hop from one document to related ones",
    "unwind": "explode expand an array or list field into one result per element",
    "external_web_search": "web search results from the internet about each result exa fresh news",
    "agentic_enrich": "multi step reasoning agent with tools enriches each result taxonomy lookup",
    "classify": "classify label each result categories safe unsafe moderation sentiment",
    "code_execution": "run custom python code script sandbox on each result",
    "document_enrich": "join enrich with fields from documents in another collection lookup by id",
    "llm_enrich": "llm writes a new field per result extract summarize tag with a prompt",
    "subscribed_listing": "screen results against a marketplace listing you subscribe to",
    "taxonomy_enrich": "tag results with taxonomy labels categories hierarchy",
    "web_scrape": "fetch download the full page html text content of each url",
    "agent_search": "agent searches iteratively calling search and filter stages as tools multi turn",
    "attribute_filter": "filter restrict by metadata field value category brand customer date range equals where clause",
    "feature_search": "search query vector semantic similarity embeddings bm25 keyword lexical text image hybrid first stage",
    "llm_filter": "llm judges each result relevant or not and drops irrelevant ones",
    "query_expand": "rewrite the query into variations synonyms raise recall fuse results",
    "aggregate": "count sum average min max group totals statistics over matched results",
    "cluster": "group results into clusters topics themes by similarity",
    "deduplicate": "remove duplicates near duplicates collapse results that share the same field url hash",
    "group_by": "one result per document product video parent collapse chunks group by field top hit per group",
    "limit": "top n results truncate cap count offset pagination page",
    "moment_group": "merge adjacent video segments clips into moments time ranges intervals",
    "sample": "random sample stratified subset of results",
    "score_threshold": "drop results below a minimum score cutoff confidence threshold",
    "summarize": "llm writes one summary answer from all retrieved results",
    "temporal": "time series per day per week per month trend histogram counts over time by date",
    "sort_attribute": "sort order by a field price date newest oldest ascending descending",
    "maxsim_rerank": "late interaction colbert multi vector maxsim rerank per token page vectors",
    "mmr": "diversify results maximal marginal relevance less redundancy variety",
    "sort_relevance": "sort by relevance score descending",
    "rerank": "rerank second pass precision cross encoder reorder top candidates",
    "score_normalize": "normalize scores to a common range min max z score before fusing",
}

#: What each builtin feature extractor is for, in the words a caller uses. The registry's descriptions are written
#: for a reader who already chose the extractor ("Multimodal extractor for VIDEO ..."); a goal says "split a video into
#: scenes" or "ocr a scanned pdf". The test fails when an extractor in the registry has no line here.
EXTRACTOR_WORDS = {
    "text_extractor": "embed text documents articles notes split text into chunks sentences paragraphs semantic text "
                      "search rag youtube captions",
    "image_extractor": "embed images photos product pictures visual similarity search images with text pdf pages "
                       "video keyframes",
    "multimodal_extractor": "video understanding split a video into segments scenes scene detection shots clips "
                            "transcription speech to text ocr on screen text descriptions captions search video audio",
    "passthrough_extractor": "no model store rows json csv metadata as documents keyword bm25 only no inference",
    "face_identity_extractor": "detect faces recognize people find a person face search photos video",
    "document_graph_extractor": "pdf extractor scanned pdf pages documents layout blocks paragraphs tables forms ocr "
                                "handwriting text from pdf",
    "audio_fingerprint_extractor": "embed audio sound music fingerprint find matching audio clips songs",
    "video_compose": "join stitch video clips pieces into one video edit compose",
    "scrolling_text_extractor": "ocr on screen text in video captions tickers scrolling marquee subtitles read text "
                                "in video",
    "transcoding_extractor": "convert transcode video to mp4 h264 h265 web playable red arri raw",
    "universal_extractor": "any file image video audio pdf one extractor embeddings descriptions ocr transcription "
                           "gemini",
    "colbert_extractor": "late interaction text search colbert token vectors maxsim",
    "colqwen_extractor": "visual document search pdf pages slides screenshots no ocr late interaction maxsim",
    "web_scraper": "crawl a website scrape web pages documentation html code blocks",
}

#: Words for a card's ``local`` value. Only "yes" says locally: a "no" card must not match a query about local use.
LOCAL_WORDS = {
    "yes": "runs locally in minipeek offline on a laptop",
    "stand_in": "minipeek runs a stand-in model",
    "needs_key": "minipeek calls it with your own provider key",
    "no": "mixpeek cloud only",
}
EXTRACTOR_PAGE = "https://mixpeek.com/docs/extract/extractors"


def compact(x: Any) -> str:
    """A ``use`` snippet as one line of JSON (an http_api sync keeps strings and drops nested objects)."""
    return json.dumps(x, separators=(",", ":"), sort_keys=False)


def embed_kind(mi: list[str]) -> str:
    """What an embedder embeds, said once: "text embedding" or "image-text embedding", never both."""
    s = set(mi)
    if len(s) >= 3:
        return "multimodal"
    if s and s <= {"text"}:
        return "text"
    if "image" in s and "text" in s:
        return "image-text"
    for k in ("image", "video", "audio", "document"):
        if k in s:
            return k
    return "/".join(sorted(s)) or "vector"


EMBED_WORDS = {
    "text": "text embedding text embedder sentence embeddings text-only",
    "multimodal": "multimodal embedding one space for text images video audio",
    "image-text": "image embedding image-text embedding search images with text queries",
    "image": "image embedding image-only visual",
    "video": "video embedding clips",
    "audio": "audio embedding sound",
    "document": "document page embedding pdf pages",
}


def task_phrase(cat: str, mi: list[str]) -> str:
    """A model's job in two or three words: "text embedding", "detection: image", "transcription: audio, video"."""
    if cat == "embedding":
        return f"{embed_kind(mi)} embedding"
    return f"{cat.replace('_', ' ')}: {', '.join(mi)}" if mi else cat.replace("_", " ")


def minipeek_onnx_model(m: dict[str, Any]) -> bool:
    """A model minipeek runs on ONNX: an fp32 ONNX format with its files, and an encoding contract.
    scripts/ci/minipeek_compat.py writes minipeek's contract/models.json from the models this selects."""
    enc = (m.get("io") or {}).get("encoding")
    onnx = [f for f in m.get("formats") or []
            if f.get("format") == "onnx" and f.get("files") and f.get("quantization") in (None, "fp32")]
    return bool(enc and onnx)


def model_local(m: dict[str, Any], table: dict[str, Any] | None) -> str:
    """Whether minipeek runs the model: yes, needs_key (a provider LLM through minipeek's llm.py) or no."""
    table = table or {}
    if m.get("function") or minipeek_onnx_model(m):  # a function record carries its own code (FUNCTION-CARDS.md)
        return "yes"
    for ex, ids in (table.get("extractor_models") or {}).items():
        if m["id"] in ids and (table.get("extractors") or {}).get(ex) == "yes":
            return "yes"
    status = (m.get("run") or {}).get("status") or (m.get("facets") or {}).get("status")
    cats = table.get("model_need_key_categories") or ("generation", "video_qa")
    if status == "api" and (m.get("task") or {}).get("category") in cats:
        return "needs_key"
    return "no"


#: The text fields of a card, in the order search_text joins them.
TEXT_FIELDS = ("name_text", "task_text", "use_text", "limits_text", "pairs_text", "evidence_text", "measured_text",
               "params_text", "forms_text")
SEARCH_TEXT_MAX = 8000

# ---- word forms ------------------------------------------------------------------------------------------------------
# The listing's BM25 does not stem, so "reranks" never met the rerank stage and "transcribes" never met whisper. Each
# card therefore carries the other forms of its task words (forms_text): the regular inflections of the word's base,
# and the derived nouns the catalog's own word lists spell. The task words are few on purpose (a model's category
# word family, a stage's or extractor's name): forms of every word lengthened the cards and lost on minipeek's
# tuning questions (registry2 run, 12-15).

_SUFFIXES = ("ications", "ication", "ations", "ation", "ings", "ing", "ers", "er", "ors", "or", "ions", "ion",
             "ies", "ied", "es", "ed", "s")
_TOKEN = re.compile(r"[^\W_]+")


def _bases(w: str) -> set[str]:
    """w and every reduction of it by one suffix, with the e, y and doubled-consonant spellings put back."""
    out = {w}
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            b = w[: -len(suf)]
            out.add(b)
            if suf in ("ies", "ied", "ication", "ications"):
                out.add(b + "y")
            if suf in ("ing", "ed", "er", "ers", "ation", "ations", "ion", "ions", "es"):
                out.add(b + "e")
            if suf in ("ion", "ions") and b.endswith("pt"):
                out.add(b[:-2] + "be")  # transcription -> transcribe
            if len(b) >= 4 and b[-1] == b[-2] and b[-1] not in "aeiouls":
                out.add(b[:-1])  # embedding -> embed
    return out


def _inflections(b: str) -> set[str]:
    """The regular inflections of a base word: -s, -ing, -ed, -er, -ers."""
    if not b.isalpha() or len(b) < 3:
        return set()
    if b.endswith("y") and b[-2] not in "aeiou":
        return {b[:-1] + "ies", b[:-1] + "ied", b + "ing", b[:-1] + "ier", b[:-1] + "iers"}
    stem = b[:-1] if b.endswith("e") else b
    if 3 <= len(b) <= 5 and b[-1] not in "aeiouwxy" and b[-2] in "aeiou" and b[-3] not in "aeiou":
        stem = b + b[-1]  # embed -> embedding, embedder
    return {b + ("es" if b.endswith(("s", "x", "z", "ch", "sh")) else "s")} | {stem + x for x in ("ing", "ed", "er", "ers")}


def _vocabulary() -> set[str]:
    """The words the catalog's own word lists spell: a derived noun is added only when one of them spells it."""
    words = [*CAT_WORDS.values(), *STAGE_WORDS.values(), *EXTRACTOR_WORDS.values(), *MOD_WORDS.values(),
             *EMBED_WORDS.values()]
    return set(_TOKEN.findall(" ".join(words).lower()))


def word_forms(words: list[str], vocab: set[str]) -> list[str]:
    """The other forms of each word: the inflections of its base (the shortest reduction ``vocab`` spells, else the
    word itself unless it already ends like an inflection), and the derived nouns ``vocab`` spells."""
    out: list[str] = []
    for w in words:
        if len(w) < 4 or not w.isalpha():
            continue
        bases = [b for b in _bases(w) if b != w and b in vocab and len(b) >= 4]
        b = min(bases, key=lambda x: (len(x), x)) if bases else w
        cand = {w} | (set() if b == w and w.endswith(_SUFFIXES) else _inflections(b))
        stem = b[:-1] if b.endswith("e") else b
        for d in (b + "ion", stem + "ion", b + "ation", stem + "ation", b + "or", stem + "or",
                  b[:-1] + "ication" if b.endswith("y") else "", b[:-2] + "ption" if b.endswith("be") else ""):
            if d and d in vocab:
                cand |= {d, d + "s"}
        if b in vocab:
            cand.add(b)
        out.extend(sorted(cand))
    return out


def task_words(c: dict[str, Any]) -> list[str]:
    """A card's task words: a model's category word and the words of its family in CAT_WORDS (embedding: embed,
    embedder), a stage's or an extractor's name."""
    kind = c.get("kind")
    if kind == "model":
        cat = c.get("category") or ""
        base = {b for b in _bases(cat.split("_")[0]) if len(b) >= 4} if cat else set()
        return [w for w in _TOKEN.findall(CAT_WORDS.get(cat, "")) if _bases(w) & base]
    name = (c.get("subject_id") or "").split("@")[0]
    return [w for w in _TOKEN.findall(name.lower()) if w != "extractor"]


def size_words(mb: float | None) -> str:
    if mb is None:
        return "hosted api no download"
    if mb < 100:
        return "tiny small lightweight under 100 MB"
    if mb < 500:
        return "small compact under 500 MB"
    if mb < 2000:
        return "medium size"
    return "large heavy"


#: Where a person reads about each result: a model's page in the model registry, a stage's section of the stage docs
#: (every model id has a page, /models/<id>; each stage a heading anchor, its id with hyphens).
MODEL_PAGE = "https://mixpeek.com/models/{}"
STAGE_PAGE = "https://mixpeek.com/docs/retrieve/stages#{}"

#: The tiers a decomposition cuts, by what a model reads: a text model embeds any text a tier holds (the text itself,
#: OCR, a transcript, a caption), an image model a still or a video frame.
TIER_INPUTS = {
    "text": ("text", "ocr_text", "transcript", "caption"),
    "image": ("image", "frame"),
    "video": ("video",),
    "audio": ("audio",),
    "document": ("page",),
}


def fits(m: dict[str, Any]) -> list[str]:
    """The tiers and inputs a model can serve: <role>:<input>, e.g. embed:text, embed:frame, rerank:text."""
    t = m.get("task") or {}
    role = {"embedding": "embed", "reranking": "rerank", "transcription": "transcribe", "detection": "detect",
            "classification": "classify", "segmentation": "segment", "face": "embed_face"}.get(t.get("category") or "")
    if not role:
        return []
    return [f"{role}:{x}" for mod in t.get("modalities_in") or [] for x in TIER_INPUTS.get(mod, (mod,))]


def local_runtime(m: dict[str, Any]) -> dict[str, Any]:
    """What a local client needs to run the model with the vectors Mixpeek makes, flat (an http_api sync drops nested
    objects). The full record, GET /v1/discovery/models/<id> (``detail``), has the rest: every file, the encoding,
    measured local cost, the wiring."""
    io = m.get("io") or {}
    enc = io.get("encoding") or {}
    onnx = next((f for f in m.get("formats") or [] if f.get("format") == "onnx" and f.get("files") and f.get("tokenizer")), None)
    wiring = m.get("mixpeek_wiring") or {}
    ex = (wiring.get("extractors") or [{}])[0]
    param = ex.get("parameter") or {}
    local = [c for c in (m.get("cost") or {}).get("local") or [] if c.get("throughput_items_per_s")]
    best = max(local, key=lambda c: c["throughput_items_per_s"]) if local else {}
    return {
        "url": MODEL_PAGE.format(m["id"]),
        "detail": f"/v1/discovery/models/{m['id']}",
        "local_onnx": bool(onnx and (enc.get("pooling") or (m.get("task") or {}).get("category") == "reranking")),
        "onnx_ref": (onnx or {}).get("artifact_repo") or (onnx or {}).get("ref"),
        "onnx_files": list((onnx or {}).get("files") or []),
        "tokenizer": (onnx or {}).get("tokenizer"),
        "pooling": enc.get("pooling"),
        "dims": enc.get("dims"),
        "max_tokens": enc.get("max_tokens"),
        "query_prefix": enc.get("query_prefix"),
        "document_prefix": enc.get("document_prefix"),
        "feature_uris": list(wiring.get("feature_uris") or []),
        "extractor": ex.get("extractor"),
        "extractor_parameter": param.get("name"),
        "extractor_value": param.get("value"),
        # a manifest-declared extractor (source.huggingface) is declared from these two
        "extractor_declared": "manifest" in (ex.get("selected_by") or ""),
        "hub_id": (m.get("identity") or {}).get("hub_id"),
        "hub_revision": (m.get("identity") or {}).get("revision"),
        "stage_parameters": [f"{p.get('stage')}.{p.get('name')}={p.get('value')}"
                             for p in wiring.get("stage_parameters") or []],
        "pairs_with_models": [p.get("model_id") for p in wiring.get("pairs_with") or [] if p.get("model_id")],
        "local_items_per_s": best.get("throughput_items_per_s"),
        "local_load_s": best.get("load_s"),
        "local_peak_ram_gb": best.get("peak_ram_gb"),
        "fits": fits(m),
    }


def model_card(m: dict[str, Any], snippet: str | None = None, local: str = "no") -> dict[str, Any]:
    """A published model record (generated/models.json) as a card, before pairs."""
    t, idn, f, run = m.get("task") or {}, m.get("identity") or {}, m.get("facets") or {}, m.get("run") or {}
    status = run.get("status") or f.get("status") or ""
    size = f.get("size_on_disk_mb") or run.get("size_on_disk_mb")
    gpus = f.get("num_gpus")
    api = status == "api"
    cpu_ok = bool(f.get("cpu_fallback")) and not api and not (isinstance(gpus, (int, float)) and gpus >= 1)
    mi, mo = list(t.get("modalities_in") or []), list(t.get("modalities_out") or [])
    cat = t.get("category") or ""
    uses = [u if isinstance(u, str) else (u.get("id") or u.get("name") or "") for u in m.get("use_cases") or []]
    rec = m.get("recommended") or {}
    conds = "; ".join(f"{c.get('note') or ''}" for c in t.get("conditions") or [])
    lic = idn.get("license") or ""
    names = " ".join(dict.fromkeys(
        x for x in [idn.get("display_name"), m["id"], m["id"].replace("-", " "), idn.get("family"),
                    (idn.get("hub_id") or "").split("/")[-1], idn.get("api_name")] if x))
    # A model that reads images, video or audio takes text only as a query or prompt: saying "text texts words
    # sentences documents" for it made SigLIP outrank E5 on "multilingual text embeddings".
    visual = bool({"image", "video", "audio"} & set(mi))
    in_words = " ".join("text queries prompts" if (x == "text" and visual) else MOD_WORDS.get(x, x) for x in mi)
    task = " ".join([task_phrase(cat, mi), cat, CAT_WORDS.get(cat, ""),
                     EMBED_WORDS.get(embed_kind(mi), "") if cat == "embedding" else "",
                     "in: " + in_words, "out: " + " ".join(MOD_WORDS.get(x, x) for x in mo), t.get("best_at") or ""])
    use = " ".join(uses + [u.replace("-", " ") for u in uses] + list(rec.get("for") or []) + [rec.get("reason") or ""]
                   + list(m.get("templates") or []))
    limits = " ".join([t.get("worst_at") or "", conds, size_words(size),
                       "runs on cpu" if cpu_ok else ("hosted api" if api else "needs gpu"),
                       f"license {lic} licensed {lic}",
                       "commercial use allowed" if idn.get("commercial_use") else "non-commercial restricted license",
                       STATUS_WORDS.get(status, status), LOCAL_WORDS.get(local, ""),
                       "formats: " + " ".join(f.get("formats") or [])])
    # a function record says what it reads and writes, so a search for what can fill a key finds it
    fn = (m.get("function") or {}).get("contract") or {}
    fn_reads = [r for x in fn.get("reads") or [] for r in x.split("|")]
    fn_writes = [f"{k}:{v}" for k, v in (fn.get("writes") or {}).items()]
    if fn:
        task += " runs as a function reads " + " ".join(fn_reads) + " writes " + " ".join(
            dict.fromkeys(w for kv in fn_writes for w in kv.split(":"))) + (" pieces" if fn.get("pieces") else "")
    items = (m.get("evidence") or {}).get("items") or []
    ev = [e for e in items if e.get("kind") != "minipeek_matrix"]
    evidence = "; ".join(f"{e.get('dataset')} {e.get('metric')} {e.get('score')}" for e in ev)[:2000]
    # minipeek's runs (catalog/evidence/minipeek, written back from its matrix): one sentence, so a goal about
    # product photos finds the model that won on them
    runs = [e for e in items if e.get("kind") == "minipeek_matrix"]
    won = sorted({str(e.get("dataset_id") or e.get("dataset")) for e in runs if e.get("won")})
    measured = (f"Measured by minipeek: won over round 0 on {len(won)} of {len(runs)} runs"
                + (f" ({', '.join(won)})" if won else "") + "." if runs else "")
    return {"key": f"model:{m['id']}", "kind": "model", "subject_id": m["id"], "name": idn.get("display_name") or m["id"],
            # an API model and an open-weights one are not variants of each other (whisper-1 hid whisper-large-v3-turbo
            # from "speech to text I can self-host"), so the family says which of the two it is
            "task": task_phrase(cat, mi), "family": f"{idn.get('family') or m['id']}:{cat}" + (":api" if api else ""),
            # availability is the catalog's run.status (how Mixpeek ships it); what the deployment answering a
            # request runs is added at request time as deployment_* (deployment.py), which also corrects runnable
            "use": snippet, "local": local,
            "availability": status, "runnable": status != "not_runnable", "category": cat, "modalities_in": mi,
            "modalities_out": mo, "license": lic, "commercial_use": bool(idn.get("commercial_use")),
            "size_mb": float(size) if size else None, "params_m": f.get("params_millions"), "cpu_ok": cpu_ok,
            "recommended": bool(rec.get("value")), "summary": (t.get("best_at") or "").split(". ")[0][:200],
            "name_text": names, "task_text": task, "use_text": use, "limits_text": limits, "evidence_text": evidence,
            "measured_text": measured, "params_text": "", "runs": len(runs), "wins": sum(bool(e.get("won")) for e in runs),
            "losses": sum(not e.get("won") for e in runs),
            "function": bool(fn), "function_reads": fn_reads, "function_writes": fn_writes,
            "function_pieces": bool(fn.get("pieces")), **local_runtime(m)}


def params_text(schema: dict[str, Any] | None) -> str:
    """A stage's parameters in words: each name and the first sentence or two of its description."""
    out = []
    for k, v in ((schema or {}).get("properties") or {}).items():
        d = re.sub(r"\s+", " ", (v.get("description") or "")).replace("OPTIONAL.", "").replace("REQUIRED.", "").strip()
        first = " ".join(re.split(r"(?<=[.])\s", d)[:2])[:300]
        out.append(f"{k.replace('_', ' ')}: {first}")
    return " ".join(out)[:3000]


def stage_card(s: dict[str, Any], use: str | None = None, local: str = "yes") -> dict[str, Any]:
    """A stage as /v1/discovery/stages lists it, as a card, before pairs."""
    uses = [u if isinstance(u, str) else json.dumps(u) for u in s.get("common_use_cases") or []]
    sid = s["stage_id"]
    return {"key": f"stage:{sid}", "kind": "stage", "subject_id": sid, "name": sid,
            "task": f"retriever stage ({s.get('category') or 'apply'})", "family": f"stage:{sid}", "use": use,
            "local": local, "availability": "stage", "runnable": True,
            "category": s.get("category") or "", "modalities_in": [], "modalities_out": [], "license": "",
            "commercial_use": True, "size_mb": None, "params_m": None, "cpu_ok": True, "recommended": False,
            "summary": (s.get("description") or "")[:200], "name_text": f"{sid} {sid.replace('_', ' ')} stage",
            "task_text": f"retriever stage {s.get('category') or ''} {s.get('description') or ''} {STAGE_WORDS.get(sid, '')}",
            "use_text": " ".join(uses), "limits_text": LOCAL_WORDS.get(local, ""), "evidence_text": "",
            "measured_text": "", "params_text": params_text(s.get("parameter_schema")), "runs": 0, "wins": 0, "losses": 0,
            "url": STAGE_PAGE.format(sid.replace("_", "-")), "detail": "/v1/discovery/stages", "fits": [f"stage:{s.get('category') or 'apply'}"]}


#: An extractor's input types in the words the model cards use (the registry says string and pdf).
EXTRACTOR_INPUT = {"string": "text", "pdf": "document", "array": "structured"}
#: An extractor card's searchable text is its name, its job in caller words (EXTRACTOR_WORDS), its inputs and where it
#: runs. Its description, output fields, parameter docs and the names of the models it wraps are left out: they made
#: an extractor outrank the model a question named ("search audio clips by a text description of the sound" found
#: universal_extractor on "description" before clap-htsat-tiny), and dropping them lost no extractor question
#: (registry_eval.json) while minipeek's tuning questions gained (registry2 run, 12-15). The models stay in ``models``.


def _first_sentence(text: str) -> str:
    plain = re.sub(r"[*`#]+", "", text or "").strip()
    return re.split(r"(?<=[.])\s", re.sub(r"\s+", " ", plain), maxsplit=1)[0][:200]


def extractor_card(e: dict[str, Any], used: list[dict[str, Any]], use: str | None, local: str,
                   note: str = "") -> dict[str, Any]:
    """A builtin feature extractor as a card, before pairs.

    ``e`` is the registry definition read flat (card_use.extractor_input): name, version, description, category,
    inputs (supported_input_types), outputs (output field names), vectors (vector index names), resource_type
    (compute_profile.resource_type: cpu, gpu or api) and parameter_schema (JSON schema). ``used`` is the catalog's
    models wired into it, each {id, name, default, api}: default when it runs with no parameter set."""
    name, ver = e["name"], e["version"]
    inputs = list(dict.fromkeys(EXTRACTOR_INPUT.get(x, x) for x in e.get("inputs") or []))
    default = [u for u in used if u.get("default")]
    gpu = e.get("resource_type") == "gpu"
    # compute_profile says where the work runs; an extractor with none (universal) is judged by its default models
    api = "api" in (e.get("resource_type"), e.get("workload_type")) or (
        e.get("resource_type") is None and any(u.get("api") for u in default))
    vectors = list(e.get("vectors") or [])
    limits = ["needs gpu" if gpu else ("calls a hosted provider api" if api else "runs on cpu"),
              LOCAL_WORDS.get(local, ""), note]
    return {"key": f"extractor:{name}@{ver}", "kind": "extractor", "subject_id": f"{name}@{ver}", "name": f"{name}@{ver}",
            "task": f"feature extractor: {', '.join(inputs)}", "family": f"extractor:{name}", "use": use, "local": local,
            "availability": "extractor", "runnable": True, "category": e.get("category") or "",
            "modalities_in": inputs, "modalities_out": ["vector"] if vectors else ["structured"], "license": "",
            "commercial_use": True, "size_mb": None, "params_m": None, "cpu_ok": not gpu and not api,
            "recommended": False, "summary": _first_sentence(e.get("description") or ""),
            # the name three times, as a model card's name_text carries its id three ways: an agent that types
            # "text extractor" finds text_extractor first, not every card that says text and extractor
            "name_text": f"{name} {name.replace('_', ' ')} {name.replace('_', ' ')} {ver} feature extractor plugin",
            "task_text": " ".join(["feature extractor plugin", e.get("category") or "", EXTRACTOR_WORDS.get(name, ""),
                                   "in: " + " ".join(MOD_WORDS.get(x, x) for x in inputs)]),
            "use_text": "", "limits_text": " ".join(x for x in limits if x), "evidence_text": "", "measured_text": "",
            "params_text": "", "runs": 0, "wins": 0,
            "losses": 0, "url": EXTRACTOR_PAGE, "detail": "/v1/discovery/extractors",
            "models": [u["id"] for u in default], "vector_indexes": vectors, "needs_gpu": gpu, "needs_api": api,
            "fits": [f"extract:{x}" for x in inputs]}


def _pairs(models: list[dict[str, Any]], cards: dict[str, dict[str, Any]],
           stage_ids: set[str] | None) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, dict[str, str]] = defaultdict(dict)
    wired: dict[str, set[str]] = defaultdict(set)
    for m in models:
        for e in (m.get("mixpeek_wiring") or {}).get("extractors") or []:
            if e.get("extractor"):
                wired[e["extractor"]].add(f"model:{m['id']}")
    # sorted, so the extractor a pair names does not depend on set order (hash seed)
    for ex, ks in sorted(wired.items()):
        if ex in BROAD:
            continue
        for a in sorted(ks):
            for b in sorted(ks - {a}):
                # two models of one category in one extractor are alternatives (E5 or MiniLM), not partners
                if a in cards and b in cards and cards[a]["category"] != cards[b]["category"]:
                    out[a].setdefault(b, f"both run in {ex}")

    def known(k: str) -> bool:
        if k in cards:
            return True
        # build.py has no stage registry: a stated stage counts unless a list says otherwise
        return k.startswith("stage:") and (stage_ids is None or k.split(":", 1)[1] in stage_ids)

    for a, b, why in STATED:
        if known(a) and known(b):
            out[a][b] = why
            out[b][a] = why
    return {k: sorted(v.items()) for k, v in out.items()}


def _name(k: str, cards: dict[str, dict[str, Any]]) -> str:
    return cards[k]["name"] if k in cards else k.split(":", 1)[1]


def finish(cards: dict[str, dict[str, Any]], models: list[dict[str, Any]], stage_ids: set[str] | None = None) -> None:
    """Fill pairs, pairs_text, search_text and id on each card, in place."""
    pr = _pairs(models, cards, stage_ids)
    # Near-identical variants (three X-CLIPs, five Gemini Flashes) share a family; each card names the others, so a
    # retriever that keeps one per family (a deduplicate stage on family) still tells the caller they exist.
    fam: dict[str, list[str]] = defaultdict(list)
    for c in cards.values():
        if c.get("family"):
            fam[c["family"]].append(c["subject_id"])
    vocab = _vocabulary()
    for k, c in cards.items():
        c["variants"] = ", ".join(sorted(x for x in fam.get(c.get("family") or "", []) if x != c["subject_id"]))[:300]
        ps = pr.get(k, [])
        c["pairs"] = [p for p, _ in ps]
        c["pairs_text"] = "; ".join(f"pairs with {_name(p, cards)} ({p.split(':', 1)[1]}): {why}" for p, why in ps)
        have = set(_TOKEN.findall(" ".join(c[f] for f in TEXT_FIELDS[:-1] if c.get(f)).lower()))
        c["forms_text"] = " ".join(f for f in dict.fromkeys(word_forms(task_words(c), vocab)) if f not in have)
        c["search_text"] = " ".join(c[f] for f in TEXT_FIELDS if c.get(f))[:SEARCH_TEXT_MAX]
        c["id"] = k  # the item id an http_api sync keys on; key stays a field it can map


def _model_cards(models: list[dict[str, Any]], uses: dict[str, str | None] | None,
                 table: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    return {f"model:{m['id']}": model_card(m, (uses or {}).get(m["id"]), model_local(m, table)) for m in models}


def model_cards(models: list[dict[str, Any]], uses: dict[str, str | None] | None = None,
                table: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Every model's card, keyed by model id (build.py's input: the published records). ``uses`` maps a model id to
    its ``use`` snippet and ``table`` is minipeek_local.json; card_use.model_cards supplies both."""
    cards = _model_cards(models, uses, table)
    finish(cards, models)
    return {c["subject_id"]: c for c in cards.values()}


def stage_cards(stages: list[dict[str, Any]], models: list[dict[str, Any]], uses: dict[str, str | None] | None = None,
                table: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Every stage's card; models are the published records, for what pairs with each stage."""
    table = table or {}
    refused, keyed = set(table.get("stages_refused") or []), table.get("stages_need_key") or {}

    def local(sid: str) -> str:
        return "no" if sid in refused else ("needs_key" if sid in keyed else "yes")

    cards = _model_cards(models, None, table)
    cards.update({f"stage:{s['stage_id']}": stage_card(s, (uses or {}).get(s["stage_id"]), local(s["stage_id"]))
                  for s in stages})
    finish(cards, models, {s["stage_id"] for s in stages})
    return [cards[f"stage:{s['stage_id']}"] for s in stages]


def extractor_cards(extractors: list[dict[str, Any]], models: list[dict[str, Any]],
                    uses: dict[str, str | None] | None = None, table: dict[str, Any] | None = None,
                    defaults: dict[str, set[str]] | None = None) -> list[dict[str, Any]]:
    """Every builtin extractor's card. ``extractors`` are flat definitions (card_use.extractor_input); ``defaults``
    maps "<name>@<version>" to the model ids it runs with no parameter set (resolve's rule, from card_use)."""
    table = table or {}
    status = {m["id"]: ((m.get("run") or {}).get("status") or (m.get("facets") or {}).get("status")) for m in models}
    names = {m["id"]: (m.get("identity") or {}).get("display_name") or m["id"] for m in models}
    wired: dict[str, list[str]] = defaultdict(list)
    for m in models:
        for w in (m.get("mixpeek_wiring") or {}).get("extractors") or []:
            if w.get("extractor") and m["id"] not in wired[w["extractor"]]:
                wired[w["extractor"]].append(m["id"])
    cards: dict[str, dict[str, Any]] = {}
    for e in extractors:
        sid = f"{e['name']}@{e['version']}"
        dflt = (defaults or {}).get(sid, set())
        used = [{"id": i, "name": names[i], "default": i in dflt, "api": status.get(i) == "api"}
                for i in sorted(wired.get(sid, []))]
        cards[f"extractor:{sid}"] = extractor_card(
            e, used, (uses or {}).get(sid), (table.get("extractors") or {}).get(e["name"], "no"),
            (table.get("extractor_notes") or {}).get(e["name"], ""))
    finish(cards, [])
    return [cards[f"extractor:{e['name']}@{e['version']}"] for e in extractors]


# ---- plugins and templates -------------------------------------------------------------------------------------------
# VISION 3.2 (Ethan, 2026-12-19): namespaces, templates and the model and plugin registry are searchable through the
# same marketplace retriever. A plugin record and a namespace template each get a card of the same flat shape.

#: Where a plugin record is documented, until a record has a page of its own.
PLUGIN_PAGE = "https://mixpeek.com/docs/extract/extractors"


def plugin_card(r: dict[str, Any], local: str = "yes", runnable: bool = True) -> dict[str, Any]:
    """A plugin record as a card, before search_text.

    ``r`` is the record read flat (card_use.plugin_input): name, version, visibility, description, reads (input name to
    media types, "video|audio"), writes (field to type), pieces, models (refs), code (bool) and tools (programs).
    ``use`` is the manifest's extractor entry that runs it, as one line of JSON."""
    name, ver = r["name"], r["version"]
    inputs = list(dict.fromkeys(t for v in (r.get("reads") or {}).values() for t in str(v).split("|") if t))
    writes = r.get("writes") or {}
    vector = any(t == "vector" for t in writes.values())
    models = list(r.get("models") or [])
    how = "runs its own code in a container with no network" if r.get("code") else (
        "embeds with its model" if vector else "runs on the platform")
    limits = [how, LOCAL_WORDS.get(local, ""), "" if runnable else "not on mixpeek cloud yet",
              ("one document per piece" if r.get("pieces") else ""),
              ("uses " + ", ".join(r.get("tools") or [])) if r.get("tools") else ""]
    use = compact({"extractor": {"name": name, "version": ver, "source": {"marketplace": name}}})
    return {"key": f"plugin:{name}@{ver}", "kind": "plugin", "subject_id": f"{name}@{ver}", "name": f"{name}@{ver}",
            "task": f"plugin: {', '.join(inputs)} to {', '.join(writes) or 'fields'}", "family": f"plugin:{name}",
            "use": use, "local": local, "availability": "plugin", "runnable": runnable,
            "category": "embedding" if vector else "plugin", "visibility": r.get("visibility") or "public",
            "modalities_in": inputs, "modalities_out": ["vector"] if vector else ["structured"], "license": "",
            "commercial_use": True, "size_mb": None, "params_m": None, "cpu_ok": True, "recommended": False,
            "summary": _first_sentence(r.get("description") or ""),
            "function_reads": ", ".join(f"{k}: {v}" for k, v in (r.get("reads") or {}).items()),
            "function_writes": ", ".join(f"{k}: {v}" for k, v in writes.items()),
            "function_pieces": bool(r.get("pieces")),
            "name_text": f"{name} {name.replace('_', ' ')} {name.replace('_', ' ')} {ver} plugin",
            "task_text": " ".join(["plugin", r.get("description") or "",
                                   "in: " + " ".join(MOD_WORDS.get(x, x) for x in inputs),
                                   "out: " + " ".join(k.replace("_", " ") for k in writes)]),
            "use_text": "", "limits_text": " ".join(x for x in limits if x), "evidence_text": "", "measured_text": "",
            "params_text": " ".join(f"{k} {v}" for k, v in (r.get("parameters") or {}).items()),
            "runs": 0, "wins": 0, "losses": 0, "url": PLUGIN_PAGE, "detail": "/v1/discovery/extractors?view=card",
            "models": models, "fits": [f"extract:{x}" for x in inputs]}


def plugin_cards(records: list[dict[str, Any]], table: dict[str, Any] | None = None,
                 runnable: bool = True) -> list[dict[str, Any]]:
    """Every public plugin record's card, in the order given. ``runnable`` is whether this deployment runs plugins for
    every organization. ``table`` is minipeek_local.json: a record it names
    under ``plugins`` takes that value, any other runs in minipeek, which loads every record from the registry."""
    local = (table or {}).get("plugins") or {}
    cards = {f"plugin:{r['name']}@{r['version']}": plugin_card(r, local.get(r["name"], "yes"), runnable)
             for r in records if (r.get("visibility") or "public") == "public"}
    finish(cards, [])
    return list(cards.values())


def template_card(t: dict[str, Any]) -> dict[str, Any]:
    """A published namespace template as a card, before search_text. ``t`` is its catalogue entry
    (generated/templates.json): slug, name, tagline, category, page, models and extractors. ``use`` is the manifest
    URL, which Studio's /manifests/apply?url= and POST /v1/manifest/apply both take."""
    slug = t["slug"]
    models = [m["id"] if isinstance(m, dict) else str(m) for m in t.get("models") or []]
    extractors = [e.get("name", "") if isinstance(e, dict) else str(e) for e in t.get("extractors") or []]
    return {"key": f"template:{slug}", "kind": "template", "subject_id": slug, "name": t.get("name") or slug,
            "task": f"namespace template: {t.get('category') or 'general'}", "family": f"template:{slug}",
            "use": f"https://mixpeek.com/templates/{slug}.namespace.yaml", "local": "", "availability": "template",
            "runnable": True, "category": t.get("category") or "", "license": "", "commercial_use": True,
            "size_mb": None, "params_m": None, "cpu_ok": True, "recommended": False,
            "summary": _first_sentence(t.get("tagline") or t.get("name") or slug),
            "name_text": f"{slug.replace('-', ' ')} {t.get('name') or ''} namespace template",
            "task_text": " ".join(["namespace template ready manifest one click", t.get("category") or "",
                                   t.get("tagline") or ""]),
            "use_text": " ".join(models + extractors).replace("_", " ").replace("-", " "), "limits_text": "",
            "evidence_text": "", "measured_text": "", "params_text": "", "runs": 0, "wins": 0, "losses": 0,
            "url": t.get("page") or f"https://mixpeek.com/templates/{slug}",
            "detail": f"/v1/public/templates/namespaces/{slug}", "models": models, "fits": []}


def template_cards(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every published (non-draft) template's card, in the order given."""
    cards = {f"template:{t['slug']}": template_card(t) for t in entries if not t.get("draft")}
    finish(cards, [])
    return list(cards.values())
