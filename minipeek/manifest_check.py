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

KINDS = (("namespace", "namespaces"), ("bucket", "buckets"), ("collection", "collections"), ("retriever", "retrievers"),
         ("cluster", "clusters"), ("taxonomy", "taxonomies"), ("trigger", "triggers"))
SECRET = re.compile(r"\$\{\{\s*secrets\.([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
IGNORED = {"name", "namespace"}


def _parse(text: str, params: dict | None) -> tuple[dict, list[dict]]:
    from .manifest import _subst

    raw = yaml.safe_load(text) or {}
    if not isinstance(raw, dict):
        raise ValueError("a manifest is a YAML mapping")
    declared = list(raw.get("parameters") or [])
    p = {x["name"]: x.get("default") for x in declared}
    p.update(params or {})
    return _subst(raw, p), declared


def _ns_of(kind: str, item: dict, default: str | None) -> str | None:
    return None if kind == "namespace" else (item.get("namespace") or default)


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
    resources = {kind: len(m.get(sec) or []) for kind, sec in KINDS if m.get(sec)}
    return {"valid": not errors, "resources": resources, "missing_secrets": missing, "errors": errors,
            "warnings": warnings, "parameters": declared}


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


def diff(svc, text: str, params: dict | None = None) -> dict:
    m, _ = _parse(text, params)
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
