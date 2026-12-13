"""The parts of a retriever execute answer that describe the run rather than its documents, built as Mixpeek's
retriever service builds them (server/api/retrievers/services.py, interactions/classification.py,
pipelines/steps.py and the filter-index check in shared/databases/utilities/queries/validators.py), from minipeek's
own stage statistics:

- interpretation: the input keys provided, the schema defaults applied, the inputs nothing in the pipeline reads,
  and the query and result-set labels;
- warnings: the unconsumed-input warning, and the advisory for a store-read filter on a field with no payload index;
- diagnostics: the per-stage summary, the stage entries and next_actions;
- steps: one sentence per stage, then the ignored inputs and defaults lines;
- the default page: the pipeline's declared breadth when the call sends no pagination.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

# services._INPUT_TEMPLATE_REF and the inputs execution itself reads
_INPUT_REF = re.compile(
    r"(?<![A-Za-z0-9_])(?:INPUT|inputs)\s*(?:\.\s*([A-Za-z0-9_]+)|\[\s*['\"]([A-Za-z0-9_]+)['\"]\s*\])", re.IGNORECASE)
_EXECUTION_INPUTS = frozenset({"top_k", "limit", "page", "page_size", "offset", "cursor"})
_IMPLICIT_INPUTS = frozenset({"session_id", "user_id"})
_INPUT_CONSUMING_STAGES = frozenset({"agent_search"})


def unconsumed_inputs(stages: list[dict], inputs: dict | None) -> list[str]:
    """The provided inputs no stage references (services.__unconsumed_names): generous about what counts as read,
    so a false quiet is possible and a false warning is not."""
    if not inputs:
        return []
    if any(s.get("stage_id") in _INPUT_CONSUMING_STAGES for s in stages or []):
        return []
    blob = json.dumps(stages or [], default=str)
    consumed = {m.group(1) or m.group(2) for m in _INPUT_REF.finditer(blob)}
    return sorted(k for k in inputs if k not in consumed and k not in _EXECUTION_INPUTS and k not in _IMPLICIT_INPUTS
                  and f'"{k}"' not in blob)


def unconsumed_warning(names: list[str]) -> str | None:
    if not names:
        return None
    shown = ", ".join(f"'{k}'" for k in names)
    return (f"Input(s) {shown} were accepted but nothing in this pipeline references them — no stage template "
            "({{INPUT.<name>}}) and no stage parameter names them — so they had NO effect on this execution. Results "
            "are computed as if they were not sent. If a stage should consume them, add the template reference in that "
            "stage's parameters; if they are meant to restrict results, express them as pre_filters on a stage instead.")


_QUESTION_OPENERS = frozenset("who what when where why how which is are was were can could does do did will would "
                              "should".split())
_IDENTIFIER = re.compile(r"[A-Za-z0-9_\-.:/]+")
_NON_TEXT = frozenset({"image", "audio", "video", "pdf", "excel", "document_reference"})


def _declared_type(schema: dict | None, key: str) -> str | None:
    f = (schema or {}).get(key)
    return f.get("type") if isinstance(f, dict) else None


def classify_query(inputs: dict | None, schema: dict | None) -> dict:
    """classification.classify_query: the first text input's lexical intent, with its evidence."""
    text = next((v.strip() for k, v in (inputs or {}).items() if isinstance(v, str) and v.strip()
                 and _declared_type(schema, k) not in _NON_TEXT), None)
    if text is None:
        for k, v in (inputs or {}).items():
            kind = _declared_type(schema, k)
            if kind in _NON_TEXT and ((isinstance(v, str) and v.strip()) or (isinstance(v, (dict, list)) and v)):
                return {"label": "media", "evidence": f"input '{k}' ({kind}) carries the query; the search runs on it"}
        return {"label": "filter_only", "evidence": "no input carries a query; execution is filters/vectors only"}
    if len(text) > 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return {"label": "exact_phrase", "evidence": f"query is quoted ({text[0]}…{text[0]}), exact-match intent"}
    tokens = text.split()
    if len(tokens) == 1 and _IDENTIFIER.fullmatch(text) and any(c.isdigit() for c in text):
        return {"label": "identifier", "evidence": "single id-shaped token with digits; lookup intent"}
    if text.endswith("?") or (tokens and tokens[0].lower() in _QUESTION_OPENERS):
        why = "ends with '?'" if text.endswith("?") else f"opens with interrogative '{tokens[0].lower()}'"
        return {"label": "question", "evidence": why}
    if len(tokens) <= 3:
        return {"label": "keyword", "evidence": f"{len(tokens)} token(s); keyword-style query"}
    return {"label": "natural_language", "evidence": f"{len(tokens)} tokens, declarative phrasing"}


def classify_result_set(scores: list, count: int, requested: int | None = None, grouped: bool = False) -> dict:
    """classification.classify_result_set: zero, single, sparse, grouped, dominated or diverse."""
    if count <= 0:
        return {"label": "zero", "evidence": "0 documents returned"}
    if count == 1:
        return {"label": "single", "evidence": "exactly 1 document returned"}
    if requested and requested >= 4:
        floor = max(2, math.ceil(0.25 * requested))
        if count < floor:
            return {"label": "sparse", "evidence": f"{count} of {requested} requested (under the {floor}-doc sparse floor)"}
    if grouped:
        return {"label": "grouped", "evidence": f"{count} group(s) from a reduce/group stage; orientation is grouped, "
                                                "not a flat score distribution"}
    nums = sorted((s for s in scores if isinstance(s, (int, float)) and not isinstance(s, bool)), reverse=True)
    if len(nums) >= 2:
        top, second = nums[0], nums[1]
        gap = top - second
        if gap >= 0.25 * max(abs(top), 1e-9):
            return {"label": "dominated",
                    "evidence": f"top score {top:.4f} leads second {second:.4f} by {gap:.4f} (>=25% of top)"}
    return {"label": "diverse", "evidence": f"{count} documents with no dominant leader"}


def interpretation(r: dict, provided: dict, documents: list[dict]) -> dict:
    """services._build_interpretation with _classified_interpretation's labels folded in."""
    schema = r.get("input_schema") or {}
    inferred = {k: f.get("default") for k, f in schema.items()
                if k not in provided and isinstance(f, dict) and f.get("default") not in (None, "")}
    requested = provided.get("top_k") or provided.get("limit")
    grouped = any(s.get("stage_id") in ("group_by", "cluster") for s in r.get("stages") or [])
    return {"provided_input_keys": sorted(provided), "inferred_inputs": inferred,
            "ignored_input_keys": unconsumed_inputs(r.get("stages") or [], provided),
            "query_class": classify_query(provided, schema),
            "result_set": classify_result_set([d.get("score") for d in documents], len(documents),
                                              requested if isinstance(requested, int) and requested > 0 else None,
                                              grouped=grouped)}


def diagnostics(stats: dict, returned: int) -> dict:
    """services.build_execution_diagnostics: each stage's counts, its filter diagnostics, and a summary line.
    next_actions holds the zeroing-filter and matched-nothing enrichment cases, as Mixpeek's."""
    stages, actions, parts = [], [], []
    for name, st in stats.items():
        meta = st.get("metadata") or {}
        entry = {"stage_name": name, "input_count": st.get("input_count"), "output_count": st.get("output_count")}
        if isinstance(meta.get("filter_diagnostics"), dict):
            entry["filter"] = meta["filter_diagnostics"]
        enriched = meta.get("documents_enriched", meta.get("enriched_count"))
        if isinstance(enriched, int) and enriched == 0 and (st.get("input_count") or 0) > 0:
            entry["enriched_count"] = 0
            actions.append({"type": "enrichment_matched_nothing", "stage": name, "documents_in": st.get("input_count"),
                            "documents_skipped": meta.get("documents_skipped"),
                            "detail": "the stage ran and enriched 0 documents; row counts are unchanged because "
                                      "enrichment does not drop rows, so this is invisible in the summary line. Check "
                                      "the stage's condition, its source field paths, and any min_score."})
        if isinstance(meta.get("warnings"), list) and meta["warnings"]:
            entry["warnings"] = meta["warnings"]
        stages.append(entry)
        parts.append(f"{name}: {entry['input_count']}→{entry['output_count']}")
    summary = " | ".join(parts) + f" (returned {returned})" if parts else f"returned {returned} documents"
    return {"summary": summary, "stages": stages, "next_actions": actions}


def steps(stats: dict, interp: dict) -> list[str]:
    """pipelines/steps.describe_steps, without the time: minipeek's times are in stage_statistics, and a sentence
    that carries one never reads the same twice."""
    out = []
    for name, st in stats.items():
        meta = st.get("metadata") or {}
        sid = meta.get("stage_id") or meta.get("stage_name")
        head = f"{name} ({sid})" if sid and sid != name else name
        detail = None
        if sid == "feature_search":
            bits = []
            if meta.get("feature_uris"):
                bits.append("searched " + ", ".join(u for u in meta["feature_uris"] if u))
            if meta.get("collection_ids_queried"):
                bits.append("in " + ", ".join(meta["collection_ids_queried"]))
            detail = " ".join(bits) or None
        counts = f"{st.get('input_count', 0)} in, {st.get('output_count', 0)} out"
        line = f"{head}: {detail}; {counts}" if detail else f"{head}: {counts}"
        if st.get("error"):
            line += f"; error: {st['error']}"
        out.append(line + ".")
    if interp.get("ignored_input_keys"):
        out.append("ignored inputs nothing reads: " + ", ".join(map(str, interp["ignored_input_keys"])) + ".")
    if interp.get("inferred_inputs"):
        out.append("defaults applied: " + ", ".join(f"{k} = {v!r}" for k, v in interp["inferred_inputs"].items()) + ".")
    return out


#: FeatureSearchStageConfig.final_top_k's default
FINAL_TOP_K_DEFAULT = 25


def declared_breadth(stages: list[dict]) -> int | None:
    """services._resolve_declared_breadth: the default page is the pipeline's final_top_k (at most 500), or for a
    stage that declares none, the widest literal per-search top_k raised to final_top_k's default."""
    breadth = None
    for s in stages or []:
        p = s.get("parameters") if isinstance(s.get("parameters"), dict) else (s.get("config") or {}).get("parameters")
        if not isinstance(p, dict):
            continue
        if "final_top_k" in p:
            v = p.get("final_top_k")
            if isinstance(v, int) and not isinstance(v, bool) and v >= 1:
                breadth = min(v, 500)
            continue
        declared = [x.get("top_k") for x in p.get("searches") or [] if isinstance(x, dict)
                    and isinstance(x.get("top_k"), int) and not isinstance(x.get("top_k"), bool) and 1 <= x["top_k"] <= 1000]
        if declared:
            breadth = max(FINAL_TOP_K_DEFAULT, min(max(declared), 500))
    return breadth


# validators: fields Mixpeek writes on every document, which never get an index advisory
_SYSTEM_FIELDS = frozenset({"document_id", "collection_id", "bucket_id", "object_id", "batch_id", "member_count",
                            "created_at", "updated_at", "root_object_id", "root_bucket_id"})
_SCENE_TIME = {"start_time": "start_time_s", "start_time_s": "start_time", "end_time": "end_time_s",
               "end_time_s": "end_time"}
_INDEX_TYPE = {("string", "date-time"): "datetime", ("string", "date"): "datetime", ("string", None): "keyword",
               ("integer", None): "integer", ("number", None): "float", ("boolean", None): "bool"}


def _condition_fields(cond: Any, out: set) -> set:
    if isinstance(cond, dict):
        if isinstance(cond.get("field"), str):
            out.add(cond["field"])
        for k in ("AND", "OR", "NOT", "and", "or", "not"):
            for c in cond.get(k) or []:
                _condition_fields(c, out)
    elif isinstance(cond, list):
        for c in cond:
            _condition_fields(c, out)
    return out


def _index_type(declared: dict | None) -> str | None:
    if not isinstance(declared, dict):
        return None
    t = declared.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), None)
    return _INDEX_TYPE.get((t, declared.get("format"))) or _INDEX_TYPE.get((t, None))


def index_advisories(params: dict, indexed: set[str], schemas: dict[str, dict] | None, namespace_id: str) -> list[str]:
    """validators._slow_filter_warning for an attribute_filter that reads the store: each condition field that is no
    system field and has no payload index, where a searched collection declares it (or none declares a schema). The
    index type is named when the declared type maps to one, else the text says how to pick it."""
    fields = _condition_fields(params.get("conditions"), set())
    if isinstance(params.get("field"), str):
        fields.add(params["field"])
    have = set(indexed) | {_SCENE_TIME[f] for f in indexed if f in _SCENE_TIME}
    out = []
    for f in sorted(fields):
        if f.startswith("_internal.") or f in _SYSTEM_FIELDS or f in have:
            continue
        known = None if schemas is None else set(schemas) | {_SCENE_TIME[k] for k in schemas if k in _SCENE_TIME}
        if known is not None and f not in known and f.split(".")[0] not in known:
            continue  # Mixpeek's matches-NOTHING case; minipeek's filter reads the stored documents and says nothing
        declared = (schemas or {}).get(f) or (schemas or {}).get(_SCENE_TIME.get(f, "")) or (schemas or {}).get(f.split(".")[0])
        kind = _index_type(declared)
        guidance = (f'payload_indexes: [{{"field_name": "{f}", "type": "{kind}"}}]' if kind else
                    f'payload_indexes: [{{"field_name": "{f}", "type": "<type>"}}] — pick the type from the field\'s '
                    "values: keyword for exact matching, datetime for timestamps, integer or float for range queries, "
                    "bool for flags. A keyword index does not accelerate a range filter.")
        out.append(f"Advisory (results are complete): filter field '{f}' has no payload index, so filtering may be "
                   f"slow on large collections. Create an index via PATCH /v1/namespaces/{namespace_id} with " + guidance)
    return out
