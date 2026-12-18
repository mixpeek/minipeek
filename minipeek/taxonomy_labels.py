"""Inline labels for a flat taxonomy, expanded into the resources it runs on, as Mixpeek's manifest does it
(shared/manifest/taxonomy_labels.py, expand_taxonomy_labels). A manifest may write

    taxonomies:
      - name: ad_tone
        type: flat
        match_on: mixpeek://text_extractor@v1/<the text vector's name>
        labels:
          - {label: offer, description: a discount or a deal on the price}

and the expansion turns it, before references are checked, into what a person would write by hand: a
`<taxonomy>-labels` bucket (one text object per label) and collection (the label text embedded into match_on), a
`<taxonomy>-lookup` retriever (the closest label to a document's vector), a seed with the label objects, and the
taxonomy's config wiring the four together. Every generated resource's description starts with
"Generated for taxonomy '<name>'", which is how a second expansion of an expanded manifest knows its own output.
The old `type: flat` + `nodes` form expands the same way.

minipeek differs from Mixpeek in one place: which features embed text is read from minipeek's own extractors
(TEXT_FEATURES) instead of Mixpeek's extractor registry.
"""
from __future__ import annotations

from . import defaults

from typing import Any

LABEL_TEXT_PROPERTY = "content"
LABEL_FIELD = "label"
QUERY_INPUT = "query_embedding"
_SCALAR_SCHEMA_TYPES = ((bool, "boolean"), (int, "number"), (float, "number"))

# extractor -> (the input a text blob is mapped to, run flags that produce its text-embeddable feature)
TEXT_FEATURES = {
    "text_extractor": ("text", {}),
    "multimodal_extractor": ("text", {"run_multimodal_embedding": True}),
    "universal_extractor": ("text", {}),
}


def generated_marker(taxonomy: str) -> str:
    return f"Generated for taxonomy '{taxonomy}'"


def generated_names(taxonomy: str) -> dict[str, str]:
    return {"bucket": f"{taxonomy}-labels", "collection": f"{taxonomy}-labels", "retriever": f"{taxonomy}-lookup"}


def _is_generated_for(entry: Any, taxonomy: str) -> bool:
    return isinstance(entry, dict) and str(entry.get("description") or "").startswith(generated_marker(taxonomy))


def _parse_feature_uri(uri: str) -> tuple[str, str, str] | None:
    if not isinstance(uri, str) or not uri.startswith("mixpeek://"):
        return None
    head, _, feature = uri[len("mixpeek://"):].partition("/")
    name, _, version = head.partition("@")
    return (name, version, feature) if name and version and feature else None


def full_feature_uri(uri: str) -> str:
    """`mixpeek://<extractor>@<version>` with no feature names the extractor's one text vector, as Mixpeek resolves
    the short form; here that is minipeek's default output for the extractor (embed.parse_uri)."""
    if not isinstance(uri, str) or not uri.startswith("mixpeek://") or "/" in uri[len("mixpeek://"):]:
        return uri
    from .extract import default_output

    name, _, version = uri[len("mixpeek://"):].partition("@")
    out = default_output(name, version or "v1") if name else None
    return f"{uri}/{out}" if out else uri


def text_embedding_plan(match_on: str) -> tuple[dict | None, str | None]:
    parsed = _parse_feature_uri(full_feature_uri(match_on))
    if parsed is None:
        return None, (f"match_on {match_on!r} is not a feature URI; write mixpeek://<extractor>@<version>/<feature>, "
                      "the feature the classified collections write")
    name, version, feature = parsed
    if name not in TEXT_FEATURES:
        return None, (f"match_on {match_on} cannot embed text: {name}@{version} does not compute {feature!r} from a "
                      "text input, so the label text would never become a vector to match. Use a feature that embeds "
                      "text, such as a multimodal embedding, or write the taxonomy config by hand")
    input_key, flags = TEXT_FEATURES[name]
    return {"extractor": name, "version": version, "input_key": input_key, "run_flags": dict(flags),
            "vector_name": f"{name}_{version}_embedding"}, None


def _targets(data: dict, taxonomy: str) -> list[dict]:
    return [c for c in data.get("collections") or []
            if any((a or {}).get("taxonomy") == taxonomy for a in c.get("taxonomy_applications") or [])]


def _labels_from(entry: dict, where: str, errors: list[str]) -> list | None:
    labels, nodes = entry.get("labels"), entry.get("nodes")
    if labels is not None and nodes:
        errors.append(f"{where}: give labels or nodes, not both; nodes is the old name")
        return None
    if labels is not None:
        return [dict(x) for x in labels]
    out = []
    for node in nodes or []:
        if node.get("children"):
            errors.append(f"{where}: node '{node.get('name')}' has children, which a flat taxonomy cannot hold; use "
                          "config with taxonomy_type hierarchical")
            return None
        out.append({LABEL_FIELD: node.get("name"), **({"description": node["description"]} if node.get("description") else {})})
    return out


def _schema_type(value: Any) -> str | None:
    if isinstance(value, str):
        return "string"
    return next((n for k, n in _SCALAR_SCHEMA_TYPES if isinstance(value, k)), None)


def _check_labels(labels: list[dict], where: str, errors: list[str]) -> dict:
    if not labels:
        errors.append(f"{where}: labels is empty; give at least one label")
    seen: set[str] = set()
    extras: dict[str, str] = {}
    for i, label in enumerate(labels):
        name = label.get(LABEL_FIELD)
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{where}: labels[{i}] needs a non-empty 'label'")
            continue
        if name in seen:
            errors.append(f"{where}: label '{name}' is given twice")
        seen.add(name)
        for key, value in label.items():
            if key in (LABEL_FIELD, "description"):
                continue
            if key == LABEL_TEXT_PROPERTY:
                errors.append(f"{where}: label '{name}' field '{key}' is reserved for the label text; put the text in "
                              "description")
                continue
            kind = _schema_type(value)
            if kind is None:
                errors.append(f"{where}: label '{name}' field '{key}' must be a string, number or boolean")
            elif extras.setdefault(key, kind) != kind:
                errors.append(f"{where}: field '{key}' is a {extras[key]} on one label and a {kind} on label '{name}'; "
                              "give it one type")
    return extras


def _written_uris(collection: dict) -> set[str] | None:
    fx = collection.get("feature_extractor") or {}
    name, version = fx.get("feature_extractor_name") or fx.get("name"), fx.get("version") or "v1"
    if not name or name not in TEXT_FEATURES:
        return None
    from . import embed

    outs = embed.outputs_of(name, fx.get("parameters") or {}) if hasattr(embed, "outputs_of") else None
    return {f"mixpeek://{name}@{version}/{o}" for o in outs} if outs else None


def _resolve_match_on(entry: dict, targets: list[dict], where: str, errors: list[str]) -> str | None:
    if entry.get("match_on"):
        return full_feature_uri(entry["match_on"])
    candidates = {u for c in targets for u in (_written_uris(c) or ()) if text_embedding_plan(u)[0] is not None}
    if len(candidates) == 1:
        return next(iter(candidates))
    found = f" The collections applying it write {', '.join(sorted(candidates))}." if candidates else ""
    errors.append(f"{where}: add match_on, the feature URI the classified collections write and the labels are "
                  f"embedded into, e.g. match_on: mixpeek://multimodal_extractor@v2/{defaults.get('outputs.multimodal_v2')}.{found}")
    return None


def _label_parameters(plan: dict, targets: list[dict], where: str, errors: list[str]) -> dict:
    params = dict(plan["run_flags"])
    dims = {((c.get("feature_extractor") or {}).get("parameters") or {}).get("output_dimensionality") for c in targets}
    dims.discard(None)
    if len(dims) > 1:
        errors.append(f"{where}: the collections applying this taxonomy write at different output_dimensionality "
                      f"({', '.join(map(str, sorted(dims)))}); one label collection can match only one")
    elif dims:
        params["output_dimensionality"] = next(iter(dims))
    return params


def build_label_resources(entry: dict, labels: list[dict], extras: dict, match_on: str, plan: dict, parameters: dict,
                          match_field: str | None = None) -> dict:
    taxonomy, namespace = entry["name"], entry.get("namespace")
    names, marker = generated_names(taxonomy), generated_marker(taxonomy)
    target = entry.get("target_field") or taxonomy.replace("-", "_")
    properties = {LABEL_TEXT_PROPERTY: {"type": "text"}, LABEL_FIELD: {"type": "string"},
                  **{k: {"type": t} for k, t in extras.items()}}
    ns = {"namespace": namespace} if namespace else {}
    bucket = {"name": names["bucket"], **ns, "description": f"{marker}: one text object per label",
              "schema": {"properties": properties}}
    extractor = {"feature_extractor_name": plan["extractor"], "version": plan["version"],
                 "input_mappings": {plan["input_key"]: LABEL_TEXT_PROPERTY},
                 "field_passthrough": [{"source_path": k} for k in (LABEL_FIELD, *extras)],
                 **({"parameters": dict(parameters)} if parameters else {})}
    collection = {"name": names["collection"], **ns, "description": f"{marker}: its labels, embedded into {match_on}",
                  "source": {"type": "bucket", "bucket": names["bucket"]}, "feature_extractor": extractor}
    query = ({"input_mode": "text", "value": "{{INPUT." + QUERY_INPUT + "}}"} if match_field
             else {"input_mode": "vector", "value": "{{INPUT." + QUERY_INPUT + "}}"})  # as Cloud stores and exports it
    retriever = {"name": names["retriever"], **ns, "description": f"{marker}: matches a document to its closest label",
                 "collections": [names["collection"]],
                 "input_schema": {QUERY_INPUT: {"type": "text" if match_field else "array", "required": True}},
                 "stages": [{"stage_name": "match", "stage_type": "filter", "stage_id": "feature_search",
                             "parameters": {"searches": [{"feature_uri": match_on, "query": query, "top_k": 1}],
                                            "final_top_k": 1}}]}
    objects = []
    for label in labels:
        text = label[LABEL_FIELD] + (f": {label['description']}" if label.get("description") else "")
        objects.append({"texts": {LABEL_TEXT_PROPERTY: text}, LABEL_FIELD: label[LABEL_FIELD],
                        **{k: label[k] for k in extras if k in label}})
    seed = {"bucket": names["bucket"], "max_objects": max(1, len(objects)), "objects": objects}
    enrichment = [{"field_path": LABEL_FIELD, "target_field": target, "merge_mode": "replace"}]
    enrichment += [{"field_path": k, "target_field": f"{target}_{k}", "merge_mode": "replace"} for k in extras]
    config = {"taxonomy_type": "flat", "retriever": names["retriever"],
              "input_mappings": [{"input_key": QUERY_INPUT, "source_type": "payload", "path": match_field} if match_field
                                 else {"input_key": QUERY_INPUT, "source_type": "vector", "path": plan["vector_name"]}],
              "source_collection": {"collection": names["collection"], "enrichment_fields": enrichment}}
    return {"bucket": bucket, "collection": collection, "retriever": retriever, "seed": seed, "config": config}


def _wants_expansion(entry: dict) -> bool:
    if entry.get("labels") is not None:
        return True
    return str(entry.get("type") or "").lower() == "flat" and bool(entry.get("nodes")) and entry.get("config") is None


def _place(data: dict, key: str, item: dict, taxonomy: str, where: str, errors: list[str], match: str = "name") -> None:
    entries = list(data.get(key) or [])
    for i, existing in enumerate(entries):
        if (existing or {}).get(match) != item[match]:
            continue
        ours = (_is_generated_for(existing, taxonomy) if key != "seed" else
                any(b.get("name") == item["bucket"] and _is_generated_for(b, taxonomy) for b in data.get("buckets") or []))
        if not ours:
            kind = {"seed": "a seed for bucket"}.get(key, key.rstrip("s"))
            errors.append(f"{where}: its labels generate {kind} '{item[match]}', and the manifest already declares one "
                          "with that name; rename yours")
            return
        entries[i] = item
        data[key] = entries
        return
    entries.append(item)
    data[key] = entries


def expand_taxonomy_labels(data: Any) -> Any:
    """Expand every taxonomy's inline labels into the resources it needs. A manifest without inline labels (or the
    old flat nodes) comes back unchanged. Raises ValueError listing every refusal."""
    if not isinstance(data, dict):
        return data
    taxonomies = data.get("taxonomies") or []
    if not any(_wants_expansion(dict(t or {})) for t in taxonomies):
        return data
    data, errors, out = dict(data), [], []
    for raw in taxonomies:
        entry = dict(raw or {})
        if not _wants_expansion(entry):
            out.append(raw)
            continue
        name = entry.get("name") or "<unnamed>"
        where, before = f"Taxonomy '{name}'", len(errors)
        kinds = {str(entry.get("type") or "flat").lower(), str((entry.get("config") or {}).get("taxonomy_type") or "flat").lower()}
        if kinds != {"flat"}:
            errors.append(f"{where}: labels need a flat taxonomy; this one is {', '.join(sorted(kinds - {'flat'}))}")
        names, config = generated_names(name), entry.get("config") or {}
        hand_wired = [k for k in ("source_collection", "retriever", "retriever_id") if config.get(k) is not None]
        ours = config.get("retriever") == names["retriever"] and \
            (config.get("source_collection") or {}).get("collection") == names["collection"]
        if hand_wired and not ours:
            errors.append(f"{where}: give labels or config.{hand_wired[0]}, not both; labels generate the label "
                          "collection and retriever the config would name")
        labels = _labels_from(entry, where, errors)
        if labels is None or len(errors) > before:
            out.append(raw)
            continue
        extras = _check_labels(labels, where, errors)
        targets, match_field, field_errors = _targets(data, name), entry.get("match_field"), len(errors)
        if match_field is not None and (not isinstance(match_field, str) or not match_field.strip()):
            errors.append(f"{where}: match_field must name a text field, e.g. description")
        if match_field and not entry.get("match_on"):
            errors.append(f"{where}: with match_field, add match_on, the text feature the field and the labels are "
                          "embedded with, e.g. match_on: mixpeek://text_extractor@v1")
        if len(errors) > field_errors:
            out.append(raw)
            continue
        match_on = _resolve_match_on(entry, targets, where, errors)
        if match_on is None or len(errors) > before:
            out.append(raw)
            continue
        plan, reason = text_embedding_plan(match_on)
        if plan is None:
            errors.append(f"{where}: {reason}")
            out.append(raw)
            continue
        parameters = _label_parameters(plan, [] if match_field else targets, where, errors)
        if len(errors) > before:
            out.append(raw)
            continue
        built = build_label_resources(entry, labels, extras, match_on, plan, parameters, match_field=match_field)
        _place(data, "buckets", built["bucket"], name, where, errors)
        _place(data, "collections", built["collection"], name, where, errors)
        _place(data, "retrievers", built["retriever"], name, where, errors)
        _place(data, "seed", built["seed"], name, where, errors, match="bucket")
        entry.pop("nodes", None)
        entry.update({"type": "flat", "labels": labels, "match_on": match_on,
                      **({"match_field": match_field} if match_field else {}), "config": built["config"]})
        out.append(entry)
    if errors:
        raise ValueError(f"Manifest validation failed with {len(errors)} error(s):\n" + "\n".join(f"  - {e}" for e in errors))
    data["taxonomies"] = out
    return data
