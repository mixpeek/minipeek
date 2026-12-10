"""The cluster -> taxonomy lifecycle as one chain (Ethan 12-09: "the full clustering -> taxonomy evolution"): clusters
on two topics become a taxonomy (centroids labelled by cluster); a third topic arrives; a drift trigger re-clusters
(k raised through Mixpeek's PATCH /v1/clusters); the taxonomy then labels a new third-topic note with the new
cluster, and re-executing the taxonomy relabels every existing note against the current clusters."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: ev, feature_extractors: [{name: text_extractor, version: v1}]}]
buckets: [{name: notes, namespace: ev, schema: {properties: {text: {type: text}}}}]
collections:
- {name: notes_c, namespace: ev, source: {type: bucket, bucket: notes}, feature_extractor: {feature_extractor_name: text_extractor,
   version: v1, input_mappings: {text: text}, field_passthrough: [{source_path: text}]}}
"""
URI = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"
H = {"X-Namespace": "ev"}


def test_drift_reclusters_and_the_taxonomy_follows(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    c = TestClient(create_app(svc.store))
    ns = svc.ns("ev")

    def add(texts):
        svc.create_objects(ns, "notes", [{"text": t} for t in texts])
        return svc.create_batch(ns, "notes", {"auto_submit": True})

    add([f"dogs and puppies playing {i}" for i in range(6)] + [f"stock market prices fall {i}" for i in range(6)])
    cl = svc.create_cluster(ns, {"cluster_name": "topics", "collection_ids": ["notes_c"], "feature_uri": URI,
                                 "algorithm": {"name": "kmeans", "parameters": {"n_clusters": 2}}})
    run1 = svc.execute_cluster(ns, cl["cluster_id"])
    svc.create_retriever(ns, {"retriever_name": "nearest_topic", "collection_identifiers": ["topics"],
                              "input_schema": {"query": {"type": "text"}},
                              "stages": [{"stage_name": "c", "stage_id": "attribute_filter", "stage_type": "filter",
                                          "parameters": {"field": "is_centroid", "operator": "eq", "value": True}},
                                         {"stage_name": "s", "stage_id": "feature_search", "stage_type": "filter",
                                          "parameters": {"final_top_k": 1, "searches": [{"feature_uri": URI, "top_k": 5,
                                                         "query": {"input_mode": "text", "value": "{{INPUT.query}}"}}]}}]})
    tax = svc.create_taxonomy(ns, {"taxonomy_name": "topic", "config": {
        "taxonomy_type": "flat", "retriever_id": "nearest_topic", "top_k": 1,
        "input_mappings": [{"input_key": "query", "source_type": "payload", "path": "text"}],
        "source_collection": {"collection_id": "topics", "enrichment_fields": [{"field_path": "cluster_label"},
                                                                              {"field_path": "cluster_id", "target_field": "topic_cluster_id"}]}}})
    coll = ns.find("collections", "notes_c")
    coll["taxonomy_applications"] = [{"taxonomy_id": tax["taxonomy_id"], "execution_mode": "materialize"}]
    ns.put("collections", coll)
    cid = coll["collection_id"]
    run1_clusters = {r["cluster_id"] for r in ns.rows("collections", ns.find("collections", "topics")["collection_id"]) if r["is_centroid"]}

    # a drift trigger, and k raised to 3 for the next run (Mixpeek's PATCH /v1/clusters/{id})
    trig = c.post("/v1/clusters/triggers", headers=H, json={"cluster_id": cl["cluster_id"], "trigger_type": "conditional",
                                                           "schedule_config": {"condition_type": "drift", "threshold": 0.0,
                                                                               "metric": "cosine_drift",
                                                                               "cooldown_seconds": 0}}).json()
    got = c.patch(f"/v1/clusters/{cl['cluster_id']}", headers=H, json={"algorithm_params": {"n_clusters": 3}})
    assert got.status_code == 200, got.text

    # the first check after creation captures the baseline (the last run's centroids) and does not fire, as Cloud's
    # evaluator does; then a third topic arrives, and the batch's drift re-clusters into three
    first = add(["a note about the sea 0"])
    assert not first.get("triggers_fired")
    bt = add([f"volcanic eruption lava ash {i}" for i in range(6)])
    assert any(f["trigger_reason"] == "drift" and f["status"] == "completed" for f in bt["triggers_fired"])
    out = ns.find("collections", "topics")
    cents = [r for r in ns.rows("collections", out["collection_id"]) if r["is_centroid"]]
    run2 = ns.get("clusters", cl["cluster_id"])["last_run"]
    assert len(cents) == 3 and run2["run_id"] != run1["run_id"]
    assert c.get(f"/v1/clusters/triggers/{trig['trigger_id']}", headers=H).json()["execution_count"] == 1

    # a new third-topic note is labelled with the new run's volcano cluster
    add(["lava pours from the volcano"])
    rows = ns.rows("collections", cid)
    new = next(d for d in rows if d.get("text") == "lava pours from the volcano")
    members = {r["source_document_id"]: r["cluster_id"] for r in ns.rows("collections", out["collection_id"]) if not r["is_centroid"]}
    volcano_cluster = {members[d["document_id"]] for d in rows if "volcanic" in str(d.get("text")) and d["document_id"] in members}
    assert len(volcano_cluster) == 1 and new["topic_cluster_id"] in volcano_cluster

    # re-executing the taxonomy relabels every existing note against the current clusters
    r = c.post(f"/v1/taxonomies/{tax['taxonomy_id']}/execute", headers=H, json={"target_collection_id": "notes_c"})
    assert r.status_code == 200, r.text
    # cluster ids are per run (cl_0..), so "is a current id" cannot catch a stale label: each note's label must be
    # the cluster the new run put it in (nearest centroid = its k-means assignment, for normalized vectors)
    notes = [d for d in ns.rows("collections", cid) if d["document_id"] in members]
    agree = sum(d.get("topic_cluster_id") == members[d["document_id"]] for d in notes)
    # threshold 0: the lava note's batch re-clustered again, so all 20 notes (with the baseline batch's one) are
    # members of the latest run
    assert len(notes) == 20 and agree == len(notes), (agree, len(notes))
    assert c.get(f"/v1/clusters/triggers/{trig['trigger_id']}", headers=H).json()["execution_count"] == 2
    assert run1_clusters == {"cl_0", "cl_1"} and {x["cluster_id"] for x in cents} == {"cl_0", "cl_1", "cl_2"}
