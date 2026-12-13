"""Does Mixpeek Cloud's flat taxonomy run its retriever's later stages (a rerank) when it materializes? (a customer's ask
#1, approved 12-09.) Built through the API with ids (the manifest path kept taxonomy names), candidates indexed
before the query document is ingested. Compares the query document's stored assignment scores with the same retriever run directly
(feature_search then rerank) and with feature_search alone. Prints one JSON line; the namespace is deleted.

    MIXPEEK_API_KEY=... python scripts/cloud_taxonomy_rerank_check.py"""
import os as _os
_os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")  # Mixpeek's own run: its API calls are internal traffic (minipeek/traffic.py)
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from minipeek import push  # noqa: E402

API = os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com")
KEY = os.environ["MIXPEEK_API_KEY"]
E5 = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"
VIDEOS = [("v1", "dog training tips for puppies"), ("v2", "stock market news today"), ("v3", "how to cook pasta"),
          ("v4", "teaching an old dog new tricks"), ("v5", "football highlights")]
ARTICLE = "How to train your new puppy to sit and stay"


def call(method, path, body=None, ns=None):
    return push._req(API, KEY, ns, method, path, body)


def wait_task(task, ns):
    for _ in range(120):
        st = str(call("GET", f"/v1/tasks/{task}", ns=ns).get("status") or "").upper()
        if st in ("COMPLETED", "COMPLETED_WITH_ERRORS", "FAILED", "CANCELLED"):
            return st
        time.sleep(5)
    return "TIMEOUT"


def ingest(bucket, rows, ns):
    ids = [call("POST", f"/v1/buckets/{bucket}/objects", r, ns=ns)["object_id"] for r in rows]
    bt = call("POST", f"/v1/buckets/{bucket}/batches", {"object_ids": ids}, ns=ns)
    sub = call("POST", f"/v1/buckets/{bucket}/batches/{bt['batch_id']}/submit", {}, ns=ns)
    return wait_task(sub.get("task_id") or bt["batch_id"], ns)


def stages(rerank: bool):
    st = [{"stage_name": "fs", "stage_type": "filter", "config": {"stage_id": "feature_search", "parameters": {
        "searches": [{"feature_uri": E5, "query": {"input_mode": "text", "value": "{{INPUT.query}}"}, "top_k": 10}],
        "final_top_k": 10}}}]
    if rerank:
        st.append({"stage_name": "rr", "stage_type": "sort", "config": {"stage_id": "rerank", "parameters": {
            "inference_name": "BAAI__bge_reranker_v2_m3", "query": "{{INPUT.query}}", "document_field": "title",
            "top_k": 10, "score_field": os.environ.get("RERANK_SCORE_FIELD", "score")}}})
    return st


def main():
    ns = f"tax-rerank-{int(time.time())}"
    rec = {"namespace": ns}
    try:
        call("POST", "/v1/namespaces", {"namespace_name": ns, "feature_extractors": [{"feature_extractor_name": "text_extractor", "version": "v1"}]})
        for _ in range(30):
            try:
                call("GET", f"/v1/namespaces/{ns}")
                break
            except push.PushError:
                time.sleep(3)
        call("POST", "/v1/buckets", {"bucket_name": "videos", "bucket_schema": {"properties": {"title": {"type": "text"}, "vid": {"type": "string"}}}}, ns=ns)
        call("POST", "/v1/buckets", {"bucket_name": "articles", "bucket_schema": {"properties": {"text": {"type": "text"}}}}, ns=ns)
        vids = call("POST", "/v1/collections", {"collection_name": "vids", "source": {"type": "bucket", "bucket_ids": ["videos"]},
                                               "feature_extractor": {"feature_extractor_name": "text_extractor", "version": "v1",
                                                                     "input_mappings": {"text": "title"},
                                                                     "field_passthrough": [{"source_path": "title"}, {"source_path": "vid"}]}}, ns=ns)
        rec["videos_batch"] = ingest("videos", [{"blobs": [{"property": "title", "type": "text", "data": t}], "vid": v}
                                                for v, t in VIDEOS], ns)
        rr = call("POST", "/v1/retrievers", {"retriever_name": "match_rr", "collection_identifiers": [vids["collection_id"]],
                                            "input_schema": {"query": {"type": "string"}}, "stages": stages(True)}, ns=ns)
        fs = call("POST", "/v1/retrievers", {"retriever_name": "match_fs", "collection_identifiers": [vids["collection_id"]],
                                            "input_schema": {"query": {"type": "string"}}, "stages": stages(False)}, ns=ns)
        tax = call("POST", "/v1/taxonomies", {"taxonomy_name": "video_match", "config": {
            "taxonomy_type": "flat", "retriever_id": rr["retriever_id"], "top_k": 3,
            "input_mappings": [{"input_key": "query", "source_type": "payload", "path": "text"}],
            "source_collection": {"collection_id": vids["collection_id"],
                                  "enrichment_fields": [{"field_path": "vid", "target_field": "rank_vids", "merge_mode": "append"}]}}}, ns=ns)
        call("POST", "/v1/collections", {"collection_name": "arts", "source": {"type": "bucket", "bucket_ids": ["articles"]},
                                        "feature_extractor": {"feature_extractor_name": "passthrough_extractor", "version": "v1",
                                                              "field_passthrough": [{"source_path": "text"}]},
                                        "taxonomy_applications": [{"taxonomy_id": tax["taxonomy_id"], "execution_mode": "materialize"}]}, ns=ns)
        rec["article_batch"] = ingest("articles", [{"blobs": [{"property": "text", "type": "text", "data": ARTICLE}]}], ns)
        docs, waited = [], 0
        for _ in range(48):  # enrichment may run as its own task after the batch: wait for the taxonomy's fields
            docs = call("POST", "/v1/collections/arts/documents/list", {"limit": 5, "return_vectors": False}, ns=ns).get("results") or []
            if docs and any(k.startswith("_taxonomy_") for k in (docs[0].get("_internal") or {})):
                break
            time.sleep(5)
            waited += 5
        rec["waited_for_taxonomy_s"] = waited
        doc = docs[0] if docs else {}
        pre = "_taxonomy_" + tax["taxonomy_id"][4:].lower() + "_"
        it = doc.get("_internal") or {}
        assign = it.get(pre + "assignments") or doc.get(pre + "assignments") or []
        rec["rank_vids"] = doc.get("rank_vids")
        rec["doc_keys"] = sorted(doc.keys())
        rec["internal_keys"] = sorted((doc.get("_internal") or {}).keys())
        rx = call("POST", f"/v1/retrievers/{rr['retriever_id']}/execute", {"inputs": {"query": ARTICLE}}, ns=ns)
        rec["rerank_warnings"] = rx.get("warnings")
        rec["rerank_stages"] = {k: {kk: v.get(kk) for kk in ("input_count", "output_count", "status", "error", "warnings")}
                                for k, v in ((rx.get("stage_statistics") or rx.get("stats") or {}).get("stages") or rx.get("stage_statistics") or {}).items()} if isinstance(rx.get("stage_statistics") or rx.get("stats"), dict) else None
        rec["exec_degraded"] = rx.get("degraded")
        rec["exec_diagnostics"] = rx.get("diagnostics")
        d0 = (rx.get("documents") or [{}])[0]
        rec["rerank_doc"] = {k: v for k, v in d0.items() if k not in ("_vectors", "document_blobs", "_internal")}
        rec["rerank_doc_internal_keys"] = sorted((d0.get("_internal") or {}).keys())
        rec["stored"] = [round(float(a.get("score") or 0), 5) for a in assign]

        def run(rid):
            r = call("POST", f"/v1/retrievers/{rid}/execute", {"inputs": {"query": ARTICLE}}, ns=ns)
            return [(d.get("vid"), round(float(d.get("score") or 0), 5)) for d in (r.get("documents") or r.get("results") or [])][:3]

        rec["direct_rerank"] = run(rr["retriever_id"])
        rec["direct_feature_search"] = run(fs["retriever_id"])
        stored_vids = rec["rank_vids"] or []
        rec["score_field"] = os.environ.get("RERANK_SCORE_FIELD", "score")
        rec["matches_rerank"] = bool(rec["stored"]) and rec["stored"] == [s for _v, s in rec["direct_rerank"]][:len(rec["stored"])]
        rec["matches_feature_search"] = bool(rec["stored"]) and rec["stored"] == [s for _v, s in rec["direct_feature_search"]][:len(rec["stored"])]
        rec["order_matches_rerank"] = stored_vids[:3] == [v for v, _s in rec["direct_rerank"]][:len(stored_vids[:3])]
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    finally:
        try:
            call("DELETE", f"/v1/namespaces/{ns}")
            rec["deleted"] = True
        except Exception:  # noqa: BLE001
            rec["deleted"] = False
    print(json.dumps(rec))
    return 0 if rec.get("matches_rerank") else 1


if __name__ == "__main__":
    sys.exit(main())
