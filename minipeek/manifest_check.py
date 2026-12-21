"""POST /v1/manifest/validate and POST /v1/manifest/diff, on Mixpeek's routes and shapes (api/manifest/controllers.py):

    validate   ValidateResult {valid, resources (count per type), missing_secrets, errors, warnings, parameters}:
               the YAML parses, its sections are known, seeds are well formed, every reference resolves (a
               collection's source bucket or collection, a retriever's collections, a feature_uri some collection
               writes), every stage is one minipeek runs, and every ${{ secrets.X }} is set. Nothing is written.
    diff       DiffResult {to_create, in_system_only, differences} of DiffItem {resource_type, name, namespace,
               action create|delete|update, details}: the manifest against the namespaces it declares, by
               Mixpeek's rule: only the fields the manifest sets are compared, and a declared field the live side
               does not hold is named "not compared" rather than passed as equal.
"""
from __future__ import annotations

import re
from typing import Any

import yaml

from . import yamlio

KINDS = (("namespace", "namespaces"), ("bucket", "buckets"), ("collection", "collections"), ("retriever", "retrievers"),
         ("cluster", "clusters"), ("taxonomy", "taxonomies"), ("trigger", "triggers"))
SECRET = re.compile(r"\$\{\{\s*secrets\.([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
IGNORED = {"name", "namespace"}


def _parse(text: str, params: dict | None) -> tuple[dict, list[dict]]:
    from .manifest import _subst

    raw = yamlio.load(text) or {}
    if not isinstance(raw, dict):
        raise ValueError("a manifest is a YAML mapping")
    declared = list(raw.get("parameters") or [])
    p = {x["name"]: x.get("default") for x in declared}
    p.update(params or {})
    from .taxonomy_labels import expand_taxonomy_labels

    return expand_taxonomy_labels(_subst(raw, p)), declared


def _ns_of(kind: str, item: dict, default: str | None) -> str | None:
    """api/manifest/controllers._namespace_of: a namespace belongs to itself."""
    return item.get("name") if kind == "namespace" else (item.get("namespace") or default)


#: the sections Mixpeek's validate counts in `resources`, each answered (0 when the manifest has none)
VALIDATE_SECTIONS = ("namespaces", "storage_connections", "buckets", "bucket_syncs", "collections", "retrievers", "alerts",
                     "clusters", "taxonomies", "triggers", "webhooks")


def validate(svc, text: str, params: dict | None = None) -> dict:
    import os

    from . import catalog, embed
    from .manifest import SKIPPED_SECTIONS, check_seeds
    from .stages import STAGES

    try:
        m, declared = _parse(text, params)
    except Exception as e:  # noqa: BLE001 - a parse error is the answer
        return {"valid": False, "resources": {}, "missing_secrets": [], "errors": [str(e)], "warnings": [],
                "parameters": []}
    errors: list[str] = []
    warnings: list[str] = []
    known = {"version", "metadata", "parameters", "seed", "edges", "acceptance", "extractors", *SKIPPED_SECTIONS,
             *(sec for _, sec in KINDS)}
    for k in sorted(set(m) - known):
        warnings.append(f"unknown section {k!r} is ignored")
    errors += check_seeds(m)
    default = (m.get("namespaces") or [{}])[0].get("name")
    have: dict[tuple[str, str | None], set[str]] = {}
    for kind, sec in KINDS:
        for item in m.get(sec) or []:
            if not isinstance(item, dict) or not item.get("name"):
                errors.append(f"every {kind} needs a name")
                continue
            have.setdefault((kind, _ns_of(kind, item, default)), set()).add(item["name"])

    def exists(kind: str, ns: str | None, name: str) -> bool:
        if name in have.get((kind, ns), set()):
            return True
        n = svc.store.find_namespace(ns) if ns else None
        return n is not None and n.find(kind + "s" if kind != "taxonomy" else "taxonomies", name) is not None

    written: set[str] = set()
    for c in m.get("collections") or []:
        from .extract import feature_uris

        ns = _ns_of("collection", c, default)
        src = c.get("source") or {}
        for b in ([src.get("bucket")] if src.get("bucket") else []) + list(src.get("bucket_ids") or []):
            if src.get("type", "bucket") == "bucket" and not exists("bucket", ns, b):
                errors.append(f"collection {c['name']}: source bucket {b!r} is not in the manifest or namespace {ns}")
        for s in ([src.get("collection")] if src.get("collection") else []) + list(src.get("collection_ids") or []):
            if src.get("type") == "collection" and not exists("collection", ns, s):
                errors.append(f"collection {c['name']}: source collection {s!r} is not in the manifest or namespace {ns}")
        try:
            written.update(embed.parse_uri(u)[2] for u in feature_uris(c.get("feature_extractor") or {}))
        except Exception:  # noqa: BLE001 - an extractor apply would refuse is reported by apply
            pass
    errors += _mapping_errors(svc, m, default)
    runnable = set(STAGES) | set(catalog.LOCAL_ONLY)
    for r in m.get("retrievers") or []:
        ns = _ns_of("retriever", r, default)
        for cname in r.get("collections") or r.get("collection_identifiers") or []:
            if not exists("collection", ns, cname):
                errors.append(f"retriever {r['name']}: collection {cname!r} is not in the manifest or namespace {ns}")
        for st in r.get("stages") or []:
            sid = st.get("stage_id") or st.get("stage_type")
            if sid and sid not in runnable and st.get("stage_id"):
                errors.append(f"retriever {r['name']}: stage {sid!r} is not a stage minipeek runs")
            for s in ((st.get("parameters") or {}).get("searches") or []):
                u = s.get("feature_uri")
                if u and written and embed.parse_uri(u)[2] not in written:
                    warnings.append(f"retriever {r['name']}: no collection in this manifest writes {u}")
    secrets = sorted(set(SECRET.findall(text)))
    missing = [s for s in secrets if not os.environ.get(s)]
    resources = {sec: len(m.get(sec) or []) for sec in VALIDATE_SECTIONS}
    return {"valid": not errors, "resources": resources, "missing_secrets": missing, "errors": errors,
            "warnings": warnings, "parameters": declared}


def _mapping_errors(svc, m: dict, default: str | None) -> list[str]:
    """Each collection's input_mappings read against the fields its source declares, by the rule collection create
    refuses them with (declared.py), so a manifest that validates clean is not refused at apply."""
    from . import declared

    buckets = {(_ns_of("bucket", b, default), b.get("name")): ((b.get("schema") or b.get("bucket_schema") or {}).get("properties") or {})
               for b in m.get("buckets") or [] if isinstance(b, dict)}
    colls = {(_ns_of("collection", c, default), c.get("name")): c for c in m.get("collections") or [] if isinstance(c, dict)}
    memo: dict = {}

    def live(ns, kind, name):
        n = svc.store.find_namespace(ns) if ns else None
        return n, (n.find(kind, name) if n is not None else None)

    def source_fields(ns, src: dict, depth: int = 0):
        if depth > 32:
            return None
        if src.get("type", "bucket") == "bucket":
            props: dict = {}
            for b in ([src.get("bucket")] if src.get("bucket") else []) + list(src.get("bucket_ids") or []):
                if (ns, b) in buckets:
                    props.update(buckets[(ns, b)])
                else:
                    n, rec = live(ns, "buckets", b)
                    props.update(((rec or {}).get("bucket_schema") or {}).get("properties") or {})
            return props
        if src.get("type") != "collection":
            return None
        out: dict = {}
        for c in ([src.get("collection")] if src.get("collection") else []) + list(src.get("collection_ids") or []):
            got = fields_of(ns, c, depth + 1)
            if got is None:
                return None
            out.update(got)
        return out

    def fields_of(ns, name, depth=0):
        if (ns, name) in memo:
            return memo[(ns, name)]
        memo[(ns, name)] = None  # a cycle declares nothing known
        c = colls.get((ns, name))
        if c is not None:
            up = source_fields(ns, c.get("source") or {}, depth)
            got = declared.collection_properties(c, up) if up is not None else None
        else:
            n, rec = live(ns, "collections", name)
            got = None
            if rec is not None:
                up = svc._source_fields(n, rec.get("source") or {})
                got = declared.collection_properties(rec, up) if up is not None else None
        memo[(ns, name)] = got
        return got

    errors = []
    for (ns, name), c in colls.items():
        src = c.get("source") or {}
        err = declared.mapping_error(c.get("feature_extractor") or {}, source_fields(ns, src),
                                     "collection" if src.get("type") == "collection" else "bucket")
        if err:
            errors.append(f"collection {name}: {err}")
    return errors


def _drift(spec: Any, live: Any, path: str, drifted: list[str], unknown: list[str]) -> None:
    if isinstance(spec, dict) and isinstance(live, dict):
        for k, v in spec.items():
            if k in IGNORED and not path:
                continue
            p = f"{path}.{k}" if path else k
            if k not in live:
                unknown.append(p)
            else:
                _drift(v, live[k], p, drifted, unknown)
    elif spec != live:
        drifted.append(path)


def diff(svc, text: str, params: dict | None = None, against_revision: int | None = None) -> dict:
    """The manifest compared with the live namespaces it declares, or with a stored revision of its one namespace."""
    m, _ = _parse(text, params)
    if against_revision is not None:
        return _diff_revision(svc, m, against_revision)
    default = (m.get("namespaces") or [{}])[0].get("name")
    declared = {n["name"] for n in m.get("namespaces") or [] if isinstance(n, dict) and n.get("name")}
    current: dict[str, list[dict]] = {sec: [] for _, sec in KINDS}
    for name in declared:
        ns = svc.store.find_namespace(name)
        if ns is None:
            continue
        live, _ = _parse(svc.export_manifest(ns, seed=False), {"namespace": name})  # the export names it a parameter
        for _, sec in KINDS:
            current[sec] += [x for x in live.get(sec) or [] if isinstance(x, dict)]
    return _compare(m, current, default)


def _diff_revision(svc, m: dict, revision: int) -> dict:
    """Mixpeek's _diff_against_revision: both sides redacted, so a stored body's redaction never reads as a change."""
    from . import revisions
    from .service import ApiError

    names = revisions.declared(m)
    if len(names) != 1:
        raise ApiError(400, f"against_revision compares one namespace's history; this manifest declares {len(names)} "
                            f"({', '.join(names) or 'none'}). Diff a manifest that declares one.")
    body = revisions.get(svc.store.root, names[0], revision)
    if body is None:
        raise ApiError(404, f"Namespace '{names[0]}' has no revision {revision}. Apply returns the revision numbers it recorded.")
    return _compare(revisions.redact(m), {sec: [x for x in body.get(sec) or [] if isinstance(x, dict)] for _, sec in KINDS},
                    names[0])


def _compare(m: dict, current: dict[str, list[dict]], default: str | None) -> dict:
    to_create, only, differences = [], [], []
    for kind, sec in KINDS:
        def key(r, kind=kind):
            return (_ns_of(kind, r, default), r.get("name"))
        prop = {key(r): r for r in m.get(sec) or [] if isinstance(r, dict)}
        cur = {key(r): r for r in current[sec]}
        for ns, name in sorted(set(prop) - set(cur), key=str):
            to_create.append({"resource_type": kind, "name": name, "namespace": ns, "action": "create", "details": None})
        for ns, name in sorted(set(cur) - set(prop), key=str):
            only.append({"resource_type": kind, "name": name, "namespace": ns, "action": "delete", "details": "Not in manifest"})
        for k, spec in prop.items():
            if k not in cur:
                continue
            drifted, unknown = [], []
            _drift(spec, cur[k], "", drifted, unknown)
            parts = (["differs: " + ", ".join(drifted)] if drifted else []) + \
                    (["not compared: " + ", ".join(unknown)] if unknown else [])
            if parts:
                differences.append({"resource_type": kind, "name": k[1], "namespace": k[0], "action": "update",
                                    "details": "; ".join(parts)})
    return {"to_create": to_create, "in_system_only": only, "differences": differences}


# ---- POST /v1/manifest/generate ------------------------------------------------------------------------------

GENERATE_PROMPT = """Write a Mixpeek namespace manifest (YAML, version '1.0') for this request:

{description}

Use only these sections: namespaces, buckets, collections, retrievers, taxonomies. Every resource names its
namespace. A collection reads a bucket (source: {{type: bucket, bucket: <name>}}) or another collection, and runs one
feature_extractor (text_extractor, image_extractor, multimodal_extractor or passthrough_extractor, version v1) with
input_mappings from the bucket's fields. A retriever searches collections with a feature_search stage whose
feature_uri is mixpeek://<extractor>@v1 and whose query value is a template such as "{{{{INPUT.query}}}}", and
declares that input in input_schema. Name the manifest {manifest_name}. Answer with the YAML only.

A complete example of the format:

{example}"""


def generate(svc, description: str, manifest_name: str = "generated-manifest", rounds: int = 2,
             inventory: dict | None = None) -> dict:
    """Cloud's manifest generate: a model writes the manifest, validate() checks it, and its errors go back to the
    model for up to `rounds` repairs. The model is minipeek's configured provider (llm.py). cost_estimate and quote
    come from Cloud's billing, which minipeek doesn't have, so they answer null and a quote error."""
    import re as _re
    from pathlib import Path

    from . import llm

    if not description:
        raise ValueError('send a JSON body {"description": "..."} or the `description` query parameter')
    example = (Path(__file__).resolve().parents[1] / "examples" / "notes.manifest.yaml")
    ex = example.read_text() if example.exists() else ""
    prompt = GENERATE_PROMPT.format(description=description, manifest_name=manifest_name, example=ex[:4000])
    text, result, n = "", None, 0
    for n in range(rounds + 1):
        raw, _ = llm.generate(prompt if n == 0 else
                              f"{prompt}\n\nYour last manifest:\n{text}\n\nIt has these errors; answer the fixed YAML "
                              f"only:\n" + "\n".join(result["errors"]), max_tokens=4000)
        m = _re.search(r"```(?:yaml)?\s*(.*?)```", raw, _re.S)
        text = (m.group(1) if m else raw).strip() + "\n"
        result = validate(svc, text)
        if result["valid"]:
            break
    return {"manifest": text, "format": "yaml", "manifest_name": manifest_name, "description": description,
            "validation": result, "repair_rounds": n, "cost_estimate": None, "suggested": None,
            "recommended_template": None,
            "quote": None if inventory is None else {"error": "minipeek has no billing; Cloud quotes indexing and "
                                                              "monthly prices for an inventory"}}
