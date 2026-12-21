"""Explicit, private registration of a trial's declarative extractor. The API owns approval."""
from __future__ import annotations

import hashlib
import http.client
import io
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from . import cloud, plugins
from .experiments import ExtractorTrial, digest, passes

_SUBMISSIONS = "/v1/extractors/submissions"


def fingerprints(manifest: str) -> dict[str, str]:
    """Remember which bytes the local plugin loader saw for each named collection."""
    if not any(p.get("kind") == "declarative" for p in plugins.REGISTRY.values()):
        return {}
    found = {}
    for collection in yaml.safe_load(manifest).get("collections") or []:
        fe = collection.get("feature_extractor") or {}
        ref = f"{fe.get('feature_extractor_name')}@{fe.get('version') or 'v1'}"
        plug = plugins.REGISTRY.get(ref, {})
        if plug.get("kind") == "declarative" and plug.get("sha256"):
            found[ref] = plug["sha256"]
    return found


def _candidate(trial, ref):
    report = trial.report
    name = report.get("winner")
    entries = report["candidates"]
    if not report.get("accepted") or name not in entries or report["status"] not in ("local", "running"):
        raise ValueError("register only a confirmed trial winner")
    first, best = next(iter(entries.values())), entries[name]
    metric = report["metric"]
    if (best["tuning"]["overall"][metric] <= first["tuning"]["overall"][metric]
            or not passes(first["heldout"], best["heldout"], report["minimum"], metric)):
        raise ValueError("the trial did not pass its quality checks")
    text = trial.svc.export_manifest(trial.svc.ns(name))
    if (digest(text) != best["manifest_sha256"] or digest((trial.out / f"{name}.yaml").read_text()) != digest(text)
            or digest((trial.out / "dataset.json").read_text()) != report["dataset_sha256"]):
        raise ValueError("the scored manifest or dataset changed")
    plugin = plugins.REGISTRY.get(ref, {})
    if plugin.get("kind") != "declarative" or ref not in best.get("plugins", {}):
        raise ValueError("select a declarative NAME@VERSION used by the winning collection")
    raw = Path(plugin["file"]).read_bytes()
    stamp = hashlib.sha256(raw).hexdigest()
    if stamp != best["plugins"][ref] or stamp != fingerprints(text).get(ref):
        raise ValueError("the local plugin changed since scoring")
    spec = yaml.safe_load(raw)
    if ref != f"{spec['name']}@{spec.get('version', 'v1')}" or not spec.get("extends") or {"code", "pipeline"} & spec.keys():
        raise ValueError("only declarative extensions can be registered here")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(zipfile.ZipInfo("plugin.yaml", date_time=(2026, 1, 1, 0, 0, 0)), raw)
    return spec, stamp, archive.getvalue()


def _put(url: str, archive: bytes):
    # Presigned storage gets only plugin.yaml. No API key or redirects. Never log a signed URL.
    dest = urlsplit(url)
    if (dest.scheme != "https" or dest.username is not None or dest.port not in (443, None)
            or not (dest.hostname or "").endswith((".amazonaws.com", ".googleapis.com", ".cloudflarestorage.com",
                                                  ".mixpeek.com"))):
        raise ValueError("unrecognized upload host")
    conn = http.client.HTTPSConnection(dest.hostname, timeout=60)
    try:
        conn.request("PUT", dest.path + ("?" + dest.query if dest.query else ""), body=archive,
                     headers={"Content-Type": "application/zip"})
        if not 200 <= conn.getresponse().status < 300:
            raise ValueError("registry storage refused the archive")
    except (OSError, http.client.HTTPException, ValueError):
        raise ValueError("plugin upload failed") from None
    finally:
        conn.close()


def register(trial: ExtractorTrial, ref: str, *, api: str = "https://api.mixpeek.com", timeout: float = 600) -> dict:
    """Submit one private YAML extension or resolve the existing version. Always re-read its approval."""
    spec, stamp, archive = _candidate(trial, ref)
    key, _ = cloud.resolve_key(trial.svc.store.root, api)
    if not key:
        raise ValueError("set MIXPEEK_API_KEY or configure a saved key for this API")
    name, version = ref.rsplit("@", 1)
    code_hash = hashlib.sha256(archive).hexdigest()

    def call(method, suffix="", body=None):
        status, result = cloud._http(api, method, _SUBMISSIONS + suffix, key, body, timeout=60)
        if status not in (200, 201, 202) or not isinstance(result, dict) or result.get("success") is False:
            raise ValueError(f"registry {method} failed (HTTP {status})")
        return result

    def matches(row):
        return (row.get("extractor_name"), row.get("version")) == (name, version)

    def submit_or_resolve():
        listing = call("GET")
        rows = listing.get("submissions")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("missing registry submission list")
        existing = [row for row in rows if matches(row)]
        # Cloud currently lists up to 100. A truncated page cannot establish uniqueness.
        if len(rows) >= 100 or listing.get("total", len(rows)) != len(rows):
            raise ValueError("incomplete registry history, cannot establish a unique version")
        if len(existing) > 1:
            raise ValueError("ambiguous registry version, choose a new version")
        if existing:
            return existing[0].get("submission_id")
        size = len(archive)
        ticket = call("POST", "/uploads", {"name": name, "version": version, "description": spec.get("description", ""),
                                           "file_name": "extractor.zip", "file_size_bytes": size})
        sid = ticket.get("submission_id")
        if not _valid_id(sid) or not isinstance(ticket.get("presigned_url"), str):
            raise ValueError("incomplete upload ticket")
        _put(ticket["presigned_url"], archive)
        call("POST", f"/uploads/{sid}/confirm", {"file_size_bytes": size})
        return sid

    previous = trial.report["status"]
    trial.report.pop("registry", None)
    trial.save("Registry", "running", f"Checking {ref}")
    try:
        sid = submit_or_resolve()
        if not _valid_id(sid):
            raise ValueError("invalid submission id")
        deadline = time.monotonic() + timeout
        while True:
            row = call("GET", "/" + sid).get("submission")
            if not isinstance(row, dict) or row.get("submission_id") != sid or not matches(row):
                raise ValueError("registry returned a different submission")
            if row.get("status") == "approved":
                break
            if row.get("status") not in ("submitted", "scanning", "validating"):
                raise ValueError(f"registry did not approve {ref} ({sid})")
            if time.monotonic() >= deadline:
                raise ValueError(f"registry validation still pending ({sid})")
            time.sleep(min(5, max(0, deadline - time.monotonic())))
        validation = row.get("validation") or {}
        digests = validation.get("digest") if isinstance(validation, dict) else None
        dim = ((spec.get("output") or {}).get("vector_index") or {}).get("dimensions")
        if (row.get("kind") != "registry_backed" or not row.get("manifest_valid") or not row.get("extractor_id")
                or row.get("code_hash") != code_hash or not isinstance(digests, dict)
                or digests.get("manifest") != stamp
                or (dim is not None and validation.get("embedding_dim") != dim)):
            raise ValueError("approved record differs from the scored plugin or lacks validation evidence")
    except Exception as exc:
        # The trial still passed: a registry error is recorded on its own step, so a later run can try again.
        trial.save("Registry", "failed", type(exc).__name__, status=previous)
        raise
    receipt = {k: row.get(k) for k in ("extractor_name", "version", "submission_id", "extractor_id",
                                        "status", "reviewed_at", "code_hash")}
    receipt.update(resource=_SUBMISSIONS + "/" + sid, plugin_sha256=stamp)
    trial.report["registry"] = receipt
    trial.save("Registry", "complete", f"{ref} approved in the private registry · {sid}", status=previous)
    return receipt


def _valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"sub_[A-Za-z0-9_-]+", value)
