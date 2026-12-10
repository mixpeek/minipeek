"""POST /v1/manifest/lint, on Mixpeek's rules and shapes (api/manifest/linting).

    lint   LintResponse {valid, results, summary} of LintResult {code, severity, message, location, suggestion,
           fix_example}: best-practice checks over a parsed manifest. valid is false only when an error is found;
           warnings and info pass.

Every rule is a pure function over the manifest dict (yaml.safe_load, then parameter substitution). The codes,
severities, messages, locations, suggestions and fix examples are Mixpeek's, formatted the same way. Results are
sorted errors, warnings, info (a stable sort, so rule order holds within a severity), and MISSING_SECRET results are
appended after the sort, as Mixpeek appends them.

Where this differs from Mixpeek, because minipeek parses a dict and has no pydantic models:
- Mixpeek answers PARSE_ERROR for any manifest its models refuse (a missing required field, an unknown key, a
  reference that does not resolve). Here PARSE_ERROR covers bad YAML, an empty file and a non-mapping only; use
  validate for the rest.
- A resource with no namespace takes the first declared namespace, as the rest of minipeek does. Mixpeek requires it.
- Configured secrets come from os.environ, as validate reads them.
- The feature URIs a collection writes come from minipeek.extract.feature_uris in place of Mixpeek's extractor registry.
"""
from __future__ import annotations

import os
import re
from typing import Any, Callable

import yaml

ERROR, WARNING, INFO = "error", "warning", "info"
_ORDER = {ERROR: 0, WARNING: 1, INFO: 2}
_SECRET = re.compile(r"\$\{\{\s*secrets\.([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")

#: Mixpeek's COMMON_STAGE_ID_MISTAKES (shared/retrievers/pipelines/models.py).
COMMON_STAGE_ID_MISTAKES = {
    "knn_search": "feature_search",
    "semantic_search": "feature_search",
    "hybrid_search": "feature_search",
    "vector_search": "feature_search",
    "feature_filter": "feature_search",
    "attribute_search": "attribute_filter",
    "filter": "attribute_filter",
    "filters": "attribute_filter",
    "metadata_filter": "attribute_filter",
    "agentic_search": "agent_search",
    "agentic": "agent_search",
    "agent": "agent_search",
    "llm_sort": "rerank",
    "llm_rerank": "rerank",
    "sort": "rerank",
    "reranker": "rerank",
}

SEARCH_STAGE_IDS = frozenset({"feature_search", "attribute_filter", "query_expand", "agent_search"})


def _result(code: str, severity: str, message: str, location: str, suggestion: str,
            fix_example: str | None = None) -> dict:
    return {"code": code, "severity": severity, "message": message, "location": location,
            "suggestion": suggestion, "fix_example": fix_example}


# ---- the manifest, read the way Mixpeek's models read it -------------------------------------------------------

def _items(m: dict, section: str) -> list[dict]:
    return [x for x in (m.get(section) or []) if isinstance(x, dict)]


def _default_ns(m: dict) -> str | None:
    ns = _items(m, "namespaces")
    return ns[0].get("name") if ns else None


def _ns(m: dict, item: dict) -> str | None:
    return item.get("namespace") or _default_ns(m)


def _stages(retriever: dict) -> list[dict]:
    """Stages normalised as Mixpeek's RetrieverStageSpec does: a nested config lends stage_id and parameters, and a
    feature_search filter written in parameters moves to the stage."""
    out = []
    for raw in retriever.get("stages") or []:
        if not isinstance(raw, dict):
            continue
        st = dict(raw)
        config = st.get("config")
        if isinstance(config, dict):
            for key, value in config.items():
                st.setdefault(key, value)
            st.pop("config", None)
        params = st.get("parameters")
        params = dict(params) if isinstance(params, dict) else {}
        if st.get("stage_id") == "feature_search":
            for key in ("pre_filters", "filters"):
                moved = params.pop(key, None)
                if moved and not st.get("pre_filters"):
                    st["pre_filters"] = moved
        st["parameters"] = params
        out.append(st)
    return out


def _collections_of(retriever: dict) -> list[str]:
    return list(retriever.get("collections") or retriever.get("collection_identifiers") or [])


def _extractor(collection: dict) -> dict | None:
    fe = collection.get("feature_extractor")
    if not isinstance(fe, dict):
        return None
    return {**fe, "feature_extractor_name": fe.get("feature_extractor_name") or fe.get("name"),
            "version": fe.get("version") or "v1"}


def _written_by_collections(m: dict) -> dict[str, set[str]]:
    """Collection name -> feature URIs it writes. A collection whose output cannot be resolved is left out, so a rule
    using this map never judges it (Mixpeek leaves out an unknown extractor or a collection with explicit features)."""
    from .extract import DEFAULT_OUTPUT, feature_uris
    from . import plugins

    written: dict[str, set[str]] = {}
    for c in _items(m, "collections"):
        fe = _extractor(c)
        if fe is None or c.get("features") or not fe["feature_extractor_name"]:
            continue
        name, ver = fe["feature_extractor_name"], fe["version"]
        known = (plugins.resolve(name, ver) is not None or name in DEFAULT_OUTPUT
                 or name in ("passthrough_extractor", "audio_fingerprint_extractor", "face_identity_extractor",
                             "multimodal_extractor"))
        if not known:
            continue
        try:
            uris = feature_uris(fe)
        except Exception:  # noqa: BLE001 - an output that cannot be resolved is not judged
            continue
        written[c.get("name")] = set(uris)
    return written


# ---- rules (api/manifest/linting/rules.py, in Mixpeek's order) --------------------------------------------------

def lint_unused_extractors(m: dict) -> list[dict]:
    used: set[tuple[Any, Any]] = set()
    for c in _items(m, "collections"):
        fe = _extractor(c)
        if fe is None:
            # Mixpeek reads collection.feature_extractor.name, which raises on a collection with no extractor; the
            # service logs the failure and the rule yields nothing for the whole manifest.
            return []
        used.add((_ns(m, c), fe["feature_extractor_name"]))
    results = []
    for ns_idx, ns in enumerate(_items(m, "namespaces")):
        for ext_idx, ext in enumerate(ns.get("feature_extractors") or []):
            ename = ext.get("name") if isinstance(ext, dict) else ext
            if (ns.get("name"), ename) not in used:
                results.append(_result(
                    "UNUSED_EXTRACTOR", WARNING,
                    f"Feature extractor '{ename}' in namespace '{ns.get('name')}' is not used by any collection",
                    f"namespaces[{ns_idx}].feature_extractors[{ext_idx}]",
                    "Remove the unused extractor to reduce complexity, or add a collection that uses it",
                    f"collections:\n  - name: new_collection\n    namespace: {ns.get('name')}\n    feature_extractor:\n      name: {ename}",
                ))
    return results


def lint_unused_collections(m: dict) -> list[dict]:
    used: set[str] = set()
    for r in _items(m, "retrievers"):
        used.update(_collections_of(r))
    for c in _items(m, "collections"):
        src = c.get("source") or {}
        if src.get("type") == "collection" and src.get("collection"):
            used.add(src["collection"])
    for cl in _items(m, "clusters"):
        used.update(cl.get("source_collections") or [])
    results = []
    for idx, c in enumerate(_items(m, "collections")):
        if c.get("name") not in used:
            results.append(_result(
                "UNUSED_COLLECTION", WARNING,
                f"Collection '{c.get('name')}' is not referenced by any retriever or cluster",
                f"collections[{idx}]",
                "Add a retriever that searches this collection, or remove it if unused",
                f"retrievers:\n  - name: search_{c.get('name')}\n    namespace: {_ns(m, c)}\n    collections:\n      - {c.get('name')}",
            ))
    return results


def lint_missing_input_schema(m: dict) -> list[dict]:
    results = []
    for idx, r in enumerate(_items(m, "retrievers")):
        has_templates = False
        template_vars: set[str] = set()
        for st in _stages(r):
            params_str = str(st["parameters"])  # Mixpeek tests the dict's repr, so this does too
            if "{{" in params_str or "{%" in params_str:
                has_templates = True
                template_vars.update(re.findall(r"\{\{\s*INPUT\.(\w+)\s*\}\}", params_str))
        if has_templates and not r.get("input_schema"):
            fix = ("input_schema:\n" + "\n".join(f"  {v}:\n    type: text\n    required: true"
                                                 for v in sorted(template_vars))
                   if template_vars else "input_schema:\n  query:\n    type: text\n    required: true")
            results.append(_result(
                "MISSING_INPUT_SCHEMA", WARNING,
                f"Retriever '{r.get('name')}' uses template variables but has no input_schema defined",
                f"retrievers[{idx}]",
                "Define input_schema to document and validate retriever inputs",
                fix,
            ))
    return results


def lint_suboptimal_stage_order(m: dict) -> list[dict]:
    expensive = {"rerank", "llm_filter", "llm_enrich", "llm_reduce", "generate"}
    filters = {"attribute_filter", "metadata_filter"}
    results = []
    for idx, r in enumerate(_items(m, "retrievers")):
        first_expensive = last_filter = None
        for s_idx, st in enumerate(_stages(r)):
            if st.get("stage_id") in expensive and first_expensive is None:
                first_expensive = s_idx
            if st.get("stage_id") in filters:
                last_filter = s_idx
        if first_expensive is not None and last_filter is not None and last_filter > first_expensive:
            results.append(_result(
                "SUBOPTIMAL_STAGE_ORDER", INFO,
                f"Retriever '{r.get('name')}' has filter stages after expensive stages",
                f"retrievers[{idx}].stages",
                "Move attribute_filter and metadata_filter stages before rerank/LLM stages to reduce processing costs",
                "# Recommended stage order:\n# 1. feature_search (vector search)\n# 2. attribute_filter (cheap filtering)\n# 3. rerank (expensive, on smaller set)",
            ))
    return results


def lint_duplicate_feature_uri(m: dict) -> list[dict]:
    results = []
    for idx, r in enumerate(_items(m, "retrievers")):
        seen: dict[str, list[int]] = {}
        for s_idx, st in enumerate(_stages(r)):
            if st.get("stage_id") in ("feature_search", "feature_filter"):
                uri = st["parameters"].get("feature_uri")
                if uri:
                    seen.setdefault(uri, []).append(s_idx)
        for uri, stages in seen.items():
            if len(stages) > 1:
                results.append(_result(
                    "DUPLICATE_FEATURE_URI", WARNING,
                    f"Retriever '{r.get('name')}' searches feature_uri '{uri}' multiple times (stages {stages})",
                    f"retrievers[{idx}].stages",
                    "Combine searches into a single stage or use different feature URIs for different purposes",
                ))
    return results


def lint_missing_description(m: dict) -> list[dict]:
    results = []
    for idx, ns in enumerate(_items(m, "namespaces")):
        if not ns.get("description"):
            results.append(_result(
                "MISSING_DESCRIPTION", INFO, f"Namespace '{ns.get('name')}' has no description", f"namespaces[{idx}]",
                "Add a description to help document the namespace's purpose",
            ))
    for idx, r in enumerate(_items(m, "retrievers")):
        if not r.get("description"):
            results.append(_result(
                "MISSING_DESCRIPTION", INFO, f"Retriever '{r.get('name')}' has no description", f"retrievers[{idx}]",
                "Add a description to document what this retriever searches for",
            ))
    return results


def lint_empty_stages(m: dict) -> list[dict]:
    results = []
    for idx, r in enumerate(_items(m, "retrievers")):
        if not any(COMMON_STAGE_ID_MISTAKES.get(st.get("stage_id"), st.get("stage_id")) in SEARCH_STAGE_IDS
                   for st in _stages(r)):
            results.append(_result(
                "NO_SEARCH_STAGE", ERROR,
                f"Retriever '{r.get('name')}' has no search stages ({', '.join(sorted(SEARCH_STAGE_IDS))})",
                f"retrievers[{idx}].stages",
                "Add at least one search stage to retrieve documents",
                "stages:\n  - stage_name: vector_search\n    stage_id: feature_search\n    parameters:\n      feature_uri: multimodal.v1.embedding\n      top_k: 25",
            ))
    return results


def lint_unused_buckets(m: dict) -> list[dict]:
    read = {(c.get("source") or {}).get("bucket") for c in _items(m, "collections")
            if (c.get("source") or {}).get("type") == "bucket" and (c.get("source") or {}).get("bucket")}
    results = []
    for idx, b in enumerate(_items(m, "buckets")):
        if b.get("name") in read:
            continue
        results.append(_result(
            "UNUSED_BUCKET", WARNING,
            f"Bucket '{b.get('name')}' is not the source of any collection, so its objects are never processed",
            f"buckets[{idx}]",
            "Add a collection whose source is this bucket, or remove the bucket",
            f"collections:\n  - name: {b.get('name')}_items\n    namespace: {_ns(m, b)}\n    source:\n      type: bucket\n      bucket: {b.get('name')}\n    feature_extractor:\n      feature_extractor_name: multimodal_extractor\n      version: v2\n      input_mappings: {{video: video}}",
        ))
    return results


def lint_taxonomy_input_not_written(m: dict) -> list[dict]:
    written = _written_by_collections(m)
    if not written:
        return []
    taxonomies = {t.get("name"): t for t in _items(m, "taxonomies")}
    results = []
    for c_idx, c in enumerate(_items(m, "collections")):
        if c.get("name") not in written:
            continue
        for a_idx, app in enumerate(c.get("taxonomy_applications") or []):
            tax = taxonomies.get(app.get("taxonomy") if isinstance(app, dict) else None)
            mappings = ((tax.get("config") or {}).get("input_mappings") if tax else None) or []
            for mapping in mappings:
                uri = mapping.get("path") if isinstance(mapping, dict) else None
                if not (isinstance(uri, str) and uri.startswith("mixpeek://")):
                    continue
                if uri in written[c["name"]]:
                    continue
                results.append(_result(
                    "TAXONOMY_INPUT_NOT_WRITTEN", WARNING,
                    f"Taxonomy '{tax.get('name')}' reads {uri}, which collection '{c['name']}' does not write",
                    f"collections[{c_idx}].taxonomy_applications[{a_idx}]",
                    f"Change the taxonomy input_mappings path to one of: {', '.join(sorted(written[c['name']])) or 'none'}; or turn on the extractor parameters on '{c['name']}' that write {uri}",
                    f"taxonomies:\n  - name: {tax.get('name')}\n    config:\n      input_mappings:\n        - {{input_key: {mapping.get('input_key', 'query_embedding')}, source_type: payload, path: \"<a URI written by {c['name']}>\"}}",
                ))
    return results


def _stage_feature_uris(value: Any, found: list[str]) -> None:
    if isinstance(value, str):
        if value.startswith("mixpeek://"):
            found.append(value)
    elif isinstance(value, dict):
        for child in value.values():
            _stage_feature_uris(child, found)
    elif isinstance(value, list):
        for child in value:
            _stage_feature_uris(child, found)


def lint_retriever_feature_not_in_collections(m: dict) -> list[dict]:
    written = _written_by_collections(m)
    if not written:
        return []
    collections = _items(m, "collections")
    results = []
    for r_idx, r in enumerate(_items(m, "retrievers")):
        names = _collections_of(r)
        if not names or any(n not in written for n in names):
            continue  # a cluster output or an unresolved collection: not judged
        available = set().union(*(written[n] for n in names))
        ns = _ns(m, r)
        namespace_wide = set().union(*(written[c.get("name")] for c in collections
                                       if _ns(m, c) == ns and c.get("name") in written))
        for s_idx, st in enumerate(_stages(r)):
            uris: list[str] = []
            _stage_feature_uris({k: v for k, v in st.items() if v is not None}, uris)
            for uri in dict.fromkeys(uris):
                if uri in available or uri not in namespace_wide:
                    continue  # written nowhere in the namespace is validate's finding
                owners = sorted(c.get("name") for c in collections
                                if _ns(m, c) == ns and uri in written.get(c.get("name"), set()))
                results.append(_result(
                    "RETRIEVER_FEATURE_NOT_IN_COLLECTIONS", WARNING,
                    f"Retriever '{r.get('name')}' searches {uri}, but none of its collections ({', '.join(names)}) write it",
                    f"retrievers[{r_idx}].stages[{s_idx}]",
                    f"Add {' or '.join(owners)} to the retriever's collections, or search a feature its collections write",
                    f"retrievers:\n  - name: {r.get('name')}\n    collections: [{', '.join(names + owners[:1])}]",
                ))
    return results


ALL_LINT_RULES: list[Callable[[dict], list[dict]]] = [
    lint_unused_extractors,
    lint_unused_collections,
    lint_missing_input_schema,
    lint_suboptimal_stage_order,
    lint_duplicate_feature_uri,
    lint_missing_description,
    lint_empty_stages,
    lint_unused_buckets,
    lint_taxonomy_input_not_written,
    lint_retriever_feature_not_in_collections,
]


def _check_secrets(m: dict) -> list[dict]:
    """MISSING_SECRET for every ${{ secrets.X }} reference whose X is not set in the environment. Mixpeek reads its
    organization's configured secrets; minipeek has none, so the environment stands in, as it does for validate."""
    found: list[tuple[str, str]] = []

    def walk(obj: Any, path: str) -> None:
        if isinstance(obj, str):
            found.extend((mt.group(1), path) for mt in _SECRET.finditer(obj))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path}.{k}" if path else str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")

    walk(m, "")
    return [_result("MISSING_SECRET", ERROR, f"Secret '{name}' is referenced but not configured", location,
                    f"Create the secret '{name}' in your organization settings before applying this manifest")
            for name, location in found if not os.environ.get(name)]


def _summary(results: list[dict]) -> dict:
    return {sev: sum(1 for r in results if r["severity"] == sev) for sev in (ERROR, WARNING, INFO)}


def _parse_error(message: str) -> dict:
    return {"valid": False,
            "results": [_result("PARSE_ERROR", ERROR, f"Failed to parse manifest: {message}", "root",
                                "Check YAML syntax and ensure all required fields are present")],
            "summary": {"error": 1, "warning": 0, "info": 0}}


def lint(text: str, params: dict | None = None, skip_rules: list[str] | None = None) -> dict:
    """Lint a YAML manifest. Returns Mixpeek's LintResponse {valid, results, summary}."""
    from .manifest import _subst

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        return _parse_error(f"Invalid YAML syntax: {e}")
    if raw is None:
        return _parse_error("Manifest file is empty")
    if not isinstance(raw, dict):
        return _parse_error("Manifest must be a YAML object/dictionary")
    p = {x["name"]: x.get("default") for x in raw.get("parameters") or [] if isinstance(x, dict) and "name" in x}
    p.update(params or {})
    m = _subst(raw, p)

    skip = set(skip_rules or [])
    results: list[dict] = []
    for rule in ALL_LINT_RULES:
        try:
            found = rule(m)
        except Exception:  # noqa: BLE001 - Mixpeek logs a failing rule and runs the rest
            continue
        results.extend(r for r in found if r["code"] not in skip)
    results.sort(key=lambda r: _ORDER[r["severity"]])
    # Mixpeek appends secret results after the sort, and its skip_rules filter does not reach them.
    results.extend(_check_secrets(m))
    summary = _summary(results)
    return {"valid": summary["error"] == 0, "results": results, "summary": summary}
