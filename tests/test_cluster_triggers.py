"""Drift and re-clustering through Mixpeek's Cluster Triggers routes (VISION: clusters for evolution and drift,
automatic re-clustering). A conditional drift trigger measures cosine_drift against the last run's centroids after
each batch and re-clusters above its threshold; an event trigger re-clusters after N documents are added."""
from fastapi.testclient import TestClient

from minipeek import cluster_triggers
from minipeek.server import create_app

M = """version: '1.0'
namespaces: [{name: ct, feature_extractors: [{name: text_extractor, version: v1}]}]
buckets: [{name: notes, namespace: ct, schema: {properties: {text: {type: text}}}}]
collections:
- {name: notes_c, namespace: ct, source: {type: bucket, bucket: notes}, feature_extractor: {feature_extractor_name: text_extractor,
   version: v1, input_mappings: {text: text}, field_passthrough: [{source_path: text}]}}
"""
URI = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"

H = {"X-Namespace": "ct"}


def test_drift_and_event_triggers_recluster(home):
    from minipeek.service import Service

    svc = Service()
    assert svc.apply_manifest(M)["success"]
    c = TestClient(create_app(svc.store))
    ns = svc.ns("ct")

    def add(texts):
        svc.create_objects(ns, "notes", [{"text": t} for t in texts])
        return svc.create_batch(ns, "notes", {"auto_submit": True})

    add([f"dogs and puppies playing {i}" for i in range(6)] + [f"stock market prices fall {i}" for i in range(6)])
    cl = svc.create_cluster(ns, {"cluster_name": "topics", "collection_ids": ["notes_c"], "feature_uri": URI,
                                 "algorithm": {"name": "kmeans", "parameters": {"n_clusters": 2}}})
    svc.execute_cluster(ns, cl["cluster_id"])

    # validation as Mixpeek validates: a type, and the schedule fields that type needs
    assert c.post("/v1/clusters/triggers", headers=H, json={"cluster_id": cl["cluster_id"], "trigger_type": "sometimes",
                                                            "schedule_config": {}}).status_code == 422
    assert c.post("/v1/clusters/triggers", headers=H, json={"cluster_id": cl["cluster_id"], "trigger_type": "conditional",
                                                            "schedule_config": {"condition_type": "drift"}}).status_code == 422
    r = c.post("/v1/clusters/triggers", headers=H, json={
        "cluster_id": cl["cluster_id"], "trigger_type": "conditional", "description": "re-cluster on drift",
        "schedule_config": {"condition_type": "drift", "threshold": 0.99, "metric": "cosine_drift"}})
    assert r.status_code == 200, r.text
    drift = r.json()
    assert drift["trigger_id"].startswith("trig_") and drift["status"] == "active" and drift["execution_count"] == 0
    ev = c.post("/v1/clusters/triggers", headers=H, json={
        "cluster_id": cl["cluster_id"], "trigger_type": "event",
        "schedule_config": {"event_type": "documents_added", "event_threshold": 3, "cooldown_seconds": 0}}).json()
    assert c.post(f"/v1/clusters/triggers/{ev['trigger_id']}/pause", headers=H).json()["status"] == "paused"

    # drift under the threshold: nothing fires
    add([f"volcanic eruption lava ash {i}" for i in range(4)])
    assert c.get(f"/v1/clusters/triggers/{drift['trigger_id']}", headers=H).json()["execution_count"] == 0
    old = ns.get("clusters", cl["cluster_id"])["last_run"]
    now = cluster_triggers.cosine_drift(cluster_triggers._vectors(svc, ns, ns.get("clusters", cl["cluster_id"])),
                                        old["centroids"])
    assert 0 < now < 0.99
    # the threshold lowered under the measured drift: the next batch re-clusters, recorded as Mixpeek records it
    assert c.patch(f"/v1/clusters/triggers/{drift['trigger_id']}", headers=H,
                   json={"schedule_config": {"threshold": now - 0.01}}).json()["schedule_config"]["threshold"] == now - 0.01
    bt = add([f"volcanic eruption lava ash {i}" for i in range(4, 8)])
    assert any(f["trigger_reason"] == "drift" and f["status"] == "completed" for f in bt["triggers_fired"])
    got = c.get(f"/v1/clusters/triggers/{drift['trigger_id']}", headers=H).json()
    new = ns.get("clusters", cl["cluster_id"])["last_run"]
    assert got["execution_count"] == 1 and got["last_execution_status"] == "completed"
    assert got["last_execution_job_id"] == new["run_id"] != old["run_id"]
    h = c.post(f"/v1/clusters/triggers/{drift['trigger_id']}/history", headers=H, json={}).json()
    assert h["total"] == 1 and h["executions"][0]["metric_value"] > now - 0.01
    # the baseline is now the re-clustered centroids
    assert ns.get("triggers", drift["trigger_id"])["baseline_snapshot"]["centroids"] == new["centroids"]
    c.post(f"/v1/clusters/triggers/{drift['trigger_id']}/pause", headers=H)

    # the event trigger counts documents added once resumed
    c.post(f"/v1/clusters/triggers/{ev['trigger_id']}/resume", headers=H)
    add(["stock market prices fall 9", "stock market prices fall 10"])
    assert c.get(f"/v1/clusters/triggers/{ev['trigger_id']}", headers=H).json()["execution_count"] == 0
    add(["stock market prices fall 11"])
    assert c.get(f"/v1/clusters/triggers/{ev['trigger_id']}", headers=H).json()["execution_count"] == 1
    lst = c.post("/v1/clusters/triggers/list", headers=H, json={"cluster_id": cl["cluster_id"]}).json()
    assert lst["total"] == 2 and set(lst) == {"results", "total", "offset", "limit"}
    assert all(not k.startswith("_") for t in lst["results"] for k in t)
    assert c.delete(f"/v1/clusters/triggers/{ev['trigger_id']}", headers=H).status_code == 200
    assert c.get(f"/v1/clusters/triggers/{ev['trigger_id']}", headers=H).status_code == 404
