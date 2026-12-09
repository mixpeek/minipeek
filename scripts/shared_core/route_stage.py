"""A minipeek retriever with MINIPEEK_SHARED_STAGES=score_threshold: that stage runs through Mixpeek's own class.
Run in a process of its own under Mixpeek's server venv (Mixpeek's top-level `mvs` package shadows mvs-format's).
Prints one JSON line: the titles served, or skipped."""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MINIPEEK_HOME", tempfile.mkdtemp(prefix="route-"))
os.environ.setdefault("MINIPEEK_SHARED_STAGES", "score_threshold")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from minipeek import shared_core  # noqa: E402

M = """version: '1.0'
namespaces: [{name: sc}]
buckets: [{name: b, namespace: sc, schema: {properties: {t: {type: string}, s: {type: number}}}}]
collections: [{name: c, namespace: sc, source: {type: bucket, bucket: b},
  feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: t}, {source_path: s}]}}]
"""

if not shared_core.available():
    print(json.dumps({"skipped": "Mixpeek's server package does not import (MINIPEEK_MIXPEEK_REPO)"}))
    sys.exit(0)
from minipeek.service import Service  # noqa: E402

svc = Service()
assert svc.apply_manifest(M)["success"]
ns = svc.ns("sc")
svc.create_objects(ns, "b", [{"t": f"x{i}", "s": i / 10} for i in range(6)])
svc.create_batch(ns, "b", {"auto_submit": True})
svc.create_retriever(ns, {"retriever_name": "r", "collection_identifiers": ["c"], "input_schema": {}, "stages": [
    {"stage_name": "all", "stage_id": "attribute_filter", "stage_type": "filter",
     "parameters": {"field": "s", "operator": "gte", "value": 0}},
    {"stage_name": "keep", "stage_id": "score_threshold", "stage_type": "reduce",
     "parameters": {"score_field": "s", "min_score": 0.3}}]})
out = svc.execute(ns, "r", {"inputs": {}})
print(json.dumps({"titles": sorted(d["t"] for d in out["documents"])}))
