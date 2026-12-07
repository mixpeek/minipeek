"""The model and stage registry explore discovers from and learns into: a Mixpeek namespace (registry/manifest.yaml,
filled by scripts/registry_sync.py) whose `find` retriever searches each model's and stage's card by BM25 and meaning.

find() asks it which models and stages fit a goal, ordered by what minipeek has measured: wins over round 0 first,
then the retriever's own order. record() writes one explore result back as evidence, so the next run starts from it.
Both read MIXPEEK_REGISTRY_KEY (and MIXPEEK_REGISTRY_API, MIXPEEK_REGISTRY_NAMESPACE). With no key, find() answers
from the local catalog (contract/models.json) with no ranking, and record() does nothing."""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import date

API = os.environ.get("MIXPEEK_REGISTRY_API", "https://api.mixpeek.com")
NS = os.environ.get("MIXPEEK_REGISTRY_NAMESPACE", "model-registry")


def _key() -> str | None:
    return os.environ.get("MIXPEEK_REGISTRY_KEY")


def _post(path: str, body: dict) -> dict:
    r = urllib.request.Request(API + path, data=json.dumps(body).encode(), method="POST",
                               headers={"Authorization": f"Bearer {_key()}", "X-Namespace": NS, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=60) as f:
        return json.loads(f.read() or b"{}")


def _local() -> list[dict]:
    path = os.path.join(os.path.dirname(__file__), "contract", "models.json")
    try:
        rows = json.load(open(path, encoding="utf-8")).get("models") or []
    except (OSError, ValueError):
        return []
    return [{"kind": "model", "subject_id": m["id"], "local_onnx": True, "wins": 0, "losses": 0, "runs": 0,
             "outputs": m.get("outputs") or [], "inference_names": m.get("inference_names") or []} for m in rows]


PUBLIC = os.environ.get("MIXPEEK_REGISTRY_PUBLIC_NAME", "mixpeek-model-registry")


def _public(query: str) -> list[dict]:
    """The published find_v2 (https://mxp.co/r/mixpeek-model-registry), with a key that can only execute it."""
    r = urllib.request.Request(f"{API}/v1/public/retrievers/{PUBLIC}/execute", method="POST",
                               data=json.dumps({"inputs": {"query": query}}).encode(),
                               headers={"X-Public-API-Key": os.environ["MIXPEEK_REGISTRY_PUBLIC_KEY"], "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=60) as f:
        return json.loads(f.read() or b"{}").get("results") or []


def find(query: str, kind: str | None = None, modality: str | None = None, local_only: bool = False) -> dict:
    """{"source": "registry"|"local", "items": [{kind, subject_id, wins, losses, runs, best_delta, ...}], "error"?}
    Reads the published retriever with MIXPEEK_REGISTRY_PUBLIC_KEY (execute-only), else the namespace with
    MIXPEEK_REGISTRY_KEY, else the local catalog."""
    if os.environ.get("MIXPEEK_REGISTRY_PUBLIC_KEY") or _key():
        try:
            docs = (_public(query) if os.environ.get("MIXPEEK_REGISTRY_PUBLIC_KEY")
                    else _post("/v1/retrievers/find_v2/execute", {"inputs": {"query": query}}).get("documents") or [])
            items = [{k: d.get(k) for k in ("kind", "subject_id", "name", "availability", "summary", "category",
                                            "modalities_in", "local_onnx", "wins", "losses", "runs", "best_delta")} | {"rank": i}
                     for i, d in enumerate(docs)]
            for x in items:  # json_transform renders numbers as text
                for f in ("wins", "losses", "runs"):
                    try:
                        x[f] = int(float(x.get(f) or 0))
                    except (TypeError, ValueError):
                        x[f] = 0
            items = [x for x in items if (not kind or x["kind"] == kind) and (not local_only or x.get("local_onnx"))
                     and (not modality or modality in (x.get("modalities_in") or "") or x["kind"] == "stage")]
            items.sort(key=lambda x: (-(x.get("wins") or 0) + (x.get("losses") or 0), x["rank"]))
            return {"source": "registry", "items": items}
        except Exception as ex:  # the registry is help, not a dependency: explore runs without it
            return {"source": "local", "items": _local(), "error": f"{type(ex).__name__}: {str(ex)[:200]}"}
    return {"source": "local", "items": [x for x in _local() if not kind or x["kind"] == kind]}


def used_by(winner: str, tree: str) -> list[str]:
    """The registry subjects ("model:<id>", "stage:<id>") a decomposition used, from explore's names for its parts."""
    out = set()
    if "rerank" in winner:
        out |= {"stage:rerank", "model:bge-reranker-v2-m3"}  # the stage runs that model
    out.add("stage:feature_search")  # every decomposition searches
    if any(x in tree for x in ("text", "ocr", "words", "said", "audio")):
        out.add("model:all-minilm-l6-v2" if "minilm" in winner else "model:multilingual-e5-large-instruct")
    if any(x in tree for x in ("siglip", "video_")):
        out.add("model:siglip-base-patch16-224")
    return sorted(out)


def record(rec: dict, data_type: str) -> int:
    """Write one explore result (its held-out check) back as evidence rows, one per model and stage its winner used."""
    if not _key():
        return 0
    h = rec.get("heldout") or {}
    metric = (rec.get("criteria") or {}).get("metric") or "f2"
    if h.get("winner") is None or h.get("baseline") is None:
        return 0
    delta = round(h["winner"] - h["baseline"], 4)
    rows = []
    for subj in used_by(rec.get("winner") or "baseline", rec.get("tree_text") or ""):
        kind, sid = subj.split(":", 1)
        rows.append({"key": f"{subj}|{rec['id']}", "subject_id": sid, "kind": kind, "data_type": data_type,
                     "task": (rec.get("goal") or "")[:300], "dataset_id": rec.get("name") or "", "metric": metric,
                     "value": h["winner"], "baseline": h["baseline"], "won": delta > 1e-9, "delta": delta,
                     "n_queries": h.get("queries") or 0, "source": "minipeek explore", "date": date.today().isoformat(),
                     "blobs": []})
    try:
        _post("/v1/buckets/evidence/objects/batch?auto_process=true", {"objects": rows})
    except Exception:
        return 0
    return len(rows)
