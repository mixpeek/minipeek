"""A namespace's own models, on Mixpeek's routes and shapes (api/models: POST /v1/namespaces/{namespace_id}/models and
the routes beside it). A trained model gets into minipeek the way it gets into Mixpeek Cloud: upload its archive, then
deploy it; a manifest or a retriever names it by its model_id, never by a local path.

- Upload: a .tar.gz archive with name, version, model_format, framework and task_type (multipart, as Cloud takes it).
  The model_id is Cloud's: <name>_<version> with dots as underscores. The archive is kept under the store
  (models/<namespace_id>/<model_id>.tar.gz) with its sha256 as model_hash, and unpacked beside it.
- Deploy: a cross-encoder (task_type score, rerank or classification with sentence-transformers or
  transformers) becomes a reranker named by its model_id, which a rerank stage names as inference_name. Any other
  task is stored and listed, and deploy answers what minipeek can't run yet.
- A deployed model stays deployed: the first use of the namespace in a new process registers it again.
Backend's F1 fixes the exact shape of a score model on Cloud: its request model (upload form, how rerank and a manifest
name the model) lands as a commit by 16:00Z 12-12, F1 on main by 18:00Z 12-13, in production 12-14. This follows
it: the request shapes within 6 h of that commit, checked against F1's tests when it is on main, replayed on Cloud
when it is in production.
"""
from __future__ import annotations

import hashlib
import shutil
import tarfile
import time
from pathlib import Path

KIND = "models"
SCORE_TASKS = ("score",)
ST_TASKS = ("embed", "score")  # F1: sentence-transformers' task_type is a closed set
FORMATS = ("safetensors", "onnx", "pytorch", "huggingface")


class ModelError(ValueError):
    pass


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def model_id(name: str, version: str) -> str:
    return f"{name}_{str(version).replace('.', '_')}"


def _dir(svc, ns) -> Path:
    d = Path(svc.store.root) / "models" / ns.id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _public(m: dict) -> dict:
    return {k: v for k, v in m.items() if not k.startswith("_")}


def upload(svc, ns, data: bytes, form: dict) -> dict:
    for k in ("name", "version", "model_format"):
        if not form.get(k):
            raise ModelError(f"{k} is required")
    if form["model_format"] not in FORMATS:
        raise ModelError(f"model_format must be one of {', '.join(FORMATS)}")
    if (form.get("framework") or "") == "sentence-transformers" and form.get("task_type") not in ST_TASKS:
        raise ModelError(f"task_type for a sentence-transformers model is one of {', '.join(ST_TASKS)}, "
                         f"got {form.get('task_type')!r}")
    mid = model_id(form["name"], form["version"])
    if ns.find(KIND, mid):
        raise FileExistsError(f"model '{mid}' already exists in this namespace; delete it or upload another version")
    base = _dir(svc, ns)
    arch = base / f"{mid}.tar.gz"
    arch.write_bytes(data)
    out = base / mid
    if out.exists():
        shutil.rmtree(out)
    try:
        with tarfile.open(arch) as t:
            mems = [m for m in t.getmembers() if not Path(m.name).name.startswith("._")]  # macOS ._* files skipped
            for mem in mems:
                if mem.name.startswith("/") or ".." in Path(mem.name).parts:
                    raise ModelError(f"archive member {mem.name!r} leaves the model's folder")
            at_root = {str(Path(m.name)).lstrip("./") for m in mems if m.isfile()}
            if form["model_format"] == "huggingface":
                missing = [f for f in ("config.json", "model.safetensors") if f not in at_root]
                if missing:
                    raise ModelError(f"the archive needs {', '.join(missing)} at its root (F1: one .tar.gz with "
                                     "config.json and model.safetensors, plus tokenizer files, at the root)")
            t.extractall(out, members=mems)
    except tarfile.TarError as e:
        arch.unlink(missing_ok=True)
        raise ModelError(f"file is not a .tar.gz model archive: {e}") from None
    root = out
    now = _now()
    rec = {"model_id": mid, "namespace_id": ns.id, "name": form["name"], "version": str(form["version"]),
           "model_archive_url": arch.as_uri(), "model_format": form["model_format"],
           "model_hash": hashlib.sha256(data).hexdigest(), "deployed": False, "deployment_info": None,
           "framework": form.get("framework"), "task_type": form.get("task_type"), "input_schema": None,
           "output_schema": None, "resource_requirements": {k: form[k] for k in ("num_cpus", "num_gpus", "memory_gb")
                                                            if form.get(k) is not None},
           "created_at": now, "updated_at": now, "_path": str(root)}
    ns.put(KIND, rec)
    return {"success": True, "model_id": mid, "deployment_status": "not_deployed", "endpoint": "",
            "model_archive_url": rec["model_archive_url"]}


def resolve(ns, ref: str | None) -> dict | None:
    """A registry reference, as F1's rerank `model` takes it: the model_id, or "name:version"."""
    if not ref:
        return None
    m = ns.find(KIND, ref)
    if m is None and ":" in ref:
        name, ver = ref.split(":", 1)
        m = ns.find(KIND, model_id(name, ver))
    return m


def _register(m: dict) -> str | None:
    """Make a stored model runnable here; -> why not, or None."""
    from . import embed

    if (m.get("task_type") or "").lower() in SCORE_TASKS:
        embed.register_reranker(m["model_id"], m["_path"])
        return None
    return (f"minipeek runs uploaded cross-encoders (task_type {', '.join(SCORE_TASKS)}); a {m.get('task_type')!r} "
            "model is stored and listed, and runs on Mixpeek Cloud")


def deploy(svc, ns, mid: str) -> dict:
    m = ns.get(KIND, mid)
    why = _register(m)
    if why:
        return {"success": False, "model_id": mid, "namespace_id": ns.id, "deployment_status": "failed", "message": why}
    m.update(deployed=True, updated_at=_now(),
             deployment_info={"endpoint": f"minipeek://{ns.name}/models/{mid}", "base_image": "minipeek (in process)",
                              "ray_cluster_url": None, "ray_deployment_name": mid, "deployed_at": _now()})
    ns.put(KIND, m)
    return {"success": True, "model_id": mid, "namespace_id": ns.id, "deployment_status": "deployed", "cached": True,
            "message": f"deployed; a rerank stage names it as inference_name {mid}"}


def redeploy_all(ns) -> None:
    for m in ns.list(KIND):
        if m.get("deployed") and m.get("_path") and Path(m["_path"]).exists():
            _register(m)


def listing(ns) -> dict:
    rows = [_public(m) for m in ns.list(KIND)]
    return {"success": True, "models": rows, "total": len(rows), "namespace_id": ns.id}


def get(ns, mid: str) -> dict:
    return {"success": True, "model": _public(ns.get(KIND, mid))}


def delete(svc, ns, mid: str) -> dict:
    m = ns.get(KIND, mid)
    from . import embed

    embed.HF_RERANKERS.pop(mid, None)
    shutil.rmtree(Path(m["_path"]).parent if Path(m["_path"]).parent.name == mid else m["_path"], ignore_errors=True)
    shutil.rmtree(_dir(svc, ns) / mid, ignore_errors=True)
    (_dir(svc, ns) / f"{mid}.tar.gz").unlink(missing_ok=True)
    ns.delete(KIND, mid)
    return {"success": True, "model_id": mid, "message": f"model {mid} deleted"}
