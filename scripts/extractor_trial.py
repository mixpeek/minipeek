"""Compare two extraction pipelines locally, then optionally deploy and replay the winner.

Run python scripts/extractor_trial.py --out DIR from the checkout. Only --plan or --push contacts
Mixpeek. The synthetic fixture uses a registered passthrough extractor and a retriever that writes a
second collection. It exercises manifest portability without uploading code or precomputed documents.
"""
from __future__ import annotations

import argparse
import json
import math
import secrets
import sys
from pathlib import Path

import yaml

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minipeek import cloud, eval_datasets  # noqa: E402
from minipeek.experiments import ExtractorTrial, digest  # noqa: E402
from minipeek.service import Service  # noqa: E402
from minipeek.store import Store  # noqa: E402

API = "https://api.mixpeek.com"
BASE = """
version: "1.0"
metadata: {name: sku-trial}
namespaces:
  - name: NS
    feature_extractors: [{name: passthrough_extractor, version: v1}]
buckets:
  - name: products
    namespace: NS
    schema: {properties: {sku: {type: string, required: true}, raw_code: {type: string, required: true}}}
    unique_key: {fields: [sku], default_policy: upsert}
collections:
  - name: source_rows
    namespace: NS
    source: {type: bucket, bucket: products}
    feature_extractor:
      feature_extractor_name: passthrough_extractor
      version: v1
      field_passthrough: [{source_path: sku}, {source_path: raw_code}]
  - name: product_codes
    namespace: NS
    source: {type: collection, collection: source_rows}
    retriever_transform:
      retriever_id: extract_code
      unique_id_field: sku
      write_back_fields:
        - {source_field: sku, target_field: sku}
        - {source_field: code, target_field: code}
retrievers:
  - name: extract_code
    namespace: NS
    collections: [source_rows]
    input_schema: {}
    stages:
      - stage_name: normalize
        stage_type: apply
        stage_id: json_transform
        parameters:
          template: >-
            {"sku": {{ DOC.sku | tojson }}, "code": {{ DOC.raw_code | trim NORMALIZE | tojson }}}
          fail_on_error: true
  - name: by_code
    namespace: NS
    collections: [product_codes]
    input_schema: {query: {type: text, required: true}}
    stages:
      - stage_name: match
        stage_type: filter
        stage_id: attribute_filter
        parameters: {field: code, operator: eq, value: "{{INPUT.query}}"}
"""


def manifest(name: str, upper: bool) -> str:
    spec = yaml.safe_load(BASE.replace("NS", name).replace("NORMALIZE", "| upper" if upper else ""))
    spec["seed"] = [{"bucket": "products", "objects": [
        {"sku": f"p{i}", "raw_code": f"  {'ab' if i % 3 else 'AB'}-{i}  "} for i in range(1, 10)
    ]}]
    return yaml.safe_dump(spec, sort_keys=False)


def dataset() -> dict:
    # Three absent codes test that the index also knows when to return nothing.
    return {"dataset_name": "product-code-v1", "relevance_field": "sku", "queries": [
        {"query_id": f"q{i}", "query_input": {"query": f"AB-{i}"},
         "relevant_documents": [f"p{i}"] if i < 10 else []} for i in range(1, 13)
    ]}


def run(out: Path, minimum: float = 1.0, plan: bool = False, push: bool = False, max_usd: float | None = None) -> bool:
    if not 0 <= minimum <= 1:
        raise ValueError("the minimum F2 must be in [0, 1]")
    if push and (max_usd is None or not math.isfinite(max_usd) or max_usd < 0):
        raise ValueError("--push requires a nonnegative --max-usd for the indexing quote")
    out.mkdir(parents=True, exist_ok=False)
    svc = Service(Store(out / "store"))
    name = "code-trial-" + secrets.token_hex(5)
    data = dataset()
    trial = ExtractorTrial(svc, out, "Product code extraction", "by_code", data, minimum=minimum)
    for ns_name, upper, change in [(name + "-base", False, "Trim surrounding spaces"),
                                   (name, True, "Also convert letters to uppercase")]:
        applied = svc.apply_manifest(manifest(ns_name, upper))
        if not applied["success"]:
            trial.save("Iterations", "failed", "Manifest apply failed", status="failed")
            raise ValueError(applied.get("errors"))
        eval_datasets.create(svc.ns(ns_name), data)
        trial.score(ns_name, change)
    name = trial.confirm(deploy=plan or push)
    report = trial.report
    if not name or not (plan or push):
        return report["accepted"]

    winner = report["candidates"][name]
    if digest(svc.export_manifest(svc.ns(name))) != winner["manifest_sha256"]:
        raise ValueError("manifest changed after scoring")
    # Push seeds and the recipe. Sending documents would skip the extraction under test.
    for dry in ([True, False] if push else [True]):
        phase = "Cloud plan" if dry else "Deploy"
        trial.save(phase, "running")
        code, result = cloud.push(svc, name, API, mode="create_only", dry_run=dry, max_usd=max_usd,
                                  verify=False, say=print)
        report["plan" if dry else "push"] = result
        if code != cloud.DONE:
            trial.save(phase, "failed", result["status"], status="failed")
            return False
        applied = next(step for step in result["steps"] if step["step"] == "apply")
        if applied["manifest_sha256"] != winner["manifest_sha256"]:
            trial.save(phase, "failed", "Manifest changed", status="failed")
            return False
        if not dry and (not applied["revision"] or not applied["seed_batches"] or
                        any(b.get("status") != "COMPLETED" or b.get("failed_objects") for b in applied["seed_batches"])):
            trial.save(phase, "failed", "Missing revision or incomplete seed", status="failed")
            return False
        if not dry:
            report["revision"] = applied["revision"]
        trial.save(phase, "complete", "Validated" if dry else f"Revision {applied['revision']}",
                   status="running" if push else "planned")
    if push:
        trial.save("Replay", "running")
        frozen = (out / "dataset.json").read_text()
        if digest(frozen) != report["dataset_sha256"]:
            raise ValueError("dataset changed after scoring")
        replay = cloud.replay_heldout(svc, name, "by_code", json.loads(frozen), k=1, api=API)
        expected = {q["query_id"]: q["f2"] for q in winner["heldout"]["queries"]}
        replay["matches_trial"] = expected == {q["query_id"]: q.get("cloud_f2") for q in replay["queries"]}
        report["replay"] = replay
        passed = replay["same"] and replay["matches_trial"]
        trial.save("Replay", "complete" if passed else "failed", status="matched" if passed else "mismatch")
        return passed
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new directory for the run")
    parser.add_argument("--min-f2", type=float, default=1.0)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--plan", action="store_true", help="check the Cloud plan without creating resources")
    flags.add_argument("--push", action="store_true", help="plan, create a fresh Cloud namespace and replay")
    parser.add_argument("--max-usd", type=float, help="maximum indexing quote in USD for --push")
    args = parser.parse_args()
    ok = run(args.out, args.min_f2, args.plan, args.push, args.max_usd)
    print("Passed" if ok else "Stopped", args.out / "trial.json")
    print(f"minipeek --home {args.out / 'store'} serve   # open Experiments")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
