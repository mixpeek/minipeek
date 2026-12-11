"""Mixpeek's unified Triggers routes (POST /v1/triggers and the routes beside it). Cloud stores every cluster trigger
here too, and evaluates them with api/triggers/conditions/evaluator.py: these tests hold minipeek to those rules.

- taxonomy drift: js_divergence between the baseline label distribution and the recent assignments re-enriches
  the collection (the taxonomy half of the clusters -> taxonomies lifecycle);
- volume: growth since the baseline, absolute or as a ratio, never the total;
- a missing baseline is captured, never a reason to fire;
- schedule keys Mixpeek does not take are refused; actions Mixpeek has and minipeek does not are named.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minipeek import triggers
from minipeek.server import create_app
from minipeek.service import Service

URI = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"
M = f"""version: '1.0'
namespaces: [{{name: tg, feature_extractors: [{{name: text_extractor, version: v1}}]}}]
buckets: [{{name: notes, namespace: tg, schema: {{properties: {{text: {{type: text}}}}}}}}]
collections:
- {{name: notes_c, namespace: tg, source: {{type: bucket, bucket: notes}}, feature_extractor: {{feature_extractor_name: text_extractor,
   version: v1, input_mappings: {{text: text}}, field_passthrough: [{{source_path: text}}]}}}}
taxonomies:
- name: topic
  namespace: tg
  match_on: {URI}
  target_field: topic
  labels:
  - {{label: animals, description: dogs cats puppies kittens pets}}
  - {{label: finance, description: stock market prices shares trading}}
"""
H = {"X-Namespace": "tg"}


@pytest.fixture()
def env(home):
    svc = Service()
    r = svc.apply_manifest(M)
    assert r["success"], r
    ns = svc.ns("tg")

    def add(texts):
        svc.create_objects(ns, "notes", [{"text": t} for t in texts])
        return svc.create_batch(ns, "notes", {"auto_submit": True})
    return svc, ns, TestClient(create_app(svc.store)), add


def test_taxonomy_drift_reenriches_the_collection(env):
    svc, ns, c, add = env
    add([f"dogs cats puppies {i}" for i in range(8)] + ["stock market prices 0", "stock market prices 1"])
    tax = ns.find("taxonomies", "topic")
    assert c.post("/v1/collections/notes_c/apply-taxonomy", headers=H,
                  json={"taxonomy_id": tax["taxonomy_id"]}).status_code == 200
    base = triggers.label_distribution(ns, tax["taxonomy_id"])
    assert set(base) == {"animals", "finance"} and base["animals"] > base["finance"]

    r = c.post("/v1/triggers", headers=H, json={
        "name": "relabel on drift", "action_type": "taxonomy_enrichment",
        "action_config": {"taxonomy_id": "topic", "collection_id": "notes_c"}, "trigger_type": "conditional",
        "schedule_config": {"condition_type": "drift", "threshold": 0.2, "metric": "js_divergence", "cooldown_seconds": 0}})
    assert r.status_code == 200, r.text
    t = r.json()
    assert t["trigger_id"].startswith("trig_") and t["baseline_snapshot"] is None and t["is_overdue"] is False

    # the first check captures the baseline and does not fire
    assert not add(["dogs 9"]).get("triggers_fired")
    got = c.get(f"/v1/triggers/{t['trigger_id']}", headers=H).json()
    assert got["baseline_snapshot"]["label_distribution"] == pytest.approx(base)

    # the traffic turns to finance: twenty finance assignments shift the distribution, and the next batch re-enriches
    triggers.record_assignments(ns, tax["taxonomy_id"], ["finance"] * 20)
    bt = add(["stock market prices 2"])
    fired = [f for f in bt["triggers_fired"] if f["trigger_reason"] == "drift"]
    assert fired and fired[0]["status"] == "completed" and fired[0]["metric_value"] > 0.2
    assert fired[0]["result"]["documents_enriched"] == len(ns.rows("collections", ns.find("collections", "notes_c")["collection_id"]))
    got = c.get(f"/v1/triggers/{t['trigger_id']}", headers=H).json()
    assert got["last_drift_measurement"]["metric_type"] == "js_divergence" and got["execution_count"] == 1
    assert got["baseline_snapshot"]["label_distribution"]["finance"] > base["finance"]  # captured again after the run
    h = c.get(f"/v1/triggers/{t['trigger_id']}/history", headers=H).json()
    assert h["total"] == 1 and h["executions"][0]["trigger_reason"] == "drift"


def test_volume_is_growth_since_the_baseline(env):
    svc, ns, c, add = env
    add([f"note {i}" for i in range(10)])
    cl = svc.create_cluster(ns, {"cluster_name": "k", "collection_ids": ["notes_c"], "feature_uri": URI,
                                 "algorithm": {"name": "kmeans", "parameters": {"n_clusters": 2}}})
    svc.execute_cluster(ns, cl["cluster_id"])
    # a threshold of 0.5 with document_count is read as +50%, as Cloud's forgiveness reads it
    t = c.post("/v1/triggers", headers=H, json={
        "action_type": "cluster", "action_config": {"cluster_id": "k"}, "trigger_type": "conditional",
        "schedule_config": {"condition_type": "volume", "threshold": 0.5, "metric": "document_count",
                            "cooldown_seconds": 0}}).json()
    assert not add(["note 10"]).get("triggers_fired")  # captures the baseline: 11 documents
    assert c.get(f"/v1/triggers/{t['trigger_id']}", headers=H).json()["baseline_snapshot"]["document_count"] == 11
    assert not add([f"more {i}" for i in range(4)]).get("triggers_fired")  # 15: +36%
    m = c.get(f"/v1/triggers/{t['trigger_id']}", headers=H).json()["last_volume_measurement"]
    assert m["growth"] == 4 and m["metric_type"] == "document_count_percent" and not m["exceeds_threshold"]
    assert m["details"]["fractional_threshold_interpreted_as_percent"] is True
    fired = add([f"more {i}" for i in range(4, 6)])["triggers_fired"]  # 17: +55%
    assert [f["trigger_reason"] for f in fired] == ["volume"] and fired[0]["metric_value"] == 17


def test_validation_execute_and_the_cluster_view(env):
    svc, ns, c, add = env
    add([f"note {i}" for i in range(6)])
    cl = svc.create_cluster(ns, {"cluster_name": "k", "collection_ids": ["notes_c"], "feature_uri": URI,
                                 "algorithm": {"name": "kmeans", "parameters": {"n_clusters": 2}}})
    bad = c.post("/v1/triggers", headers=H, json={"action_type": "cluster", "action_config": {"cluster_id": "k"},
                                                  "trigger_type": "cron", "schedule_config": {"cron_expression": "0 2 * * *",
                                                                                              "every": "night"}})
    assert bad.status_code == 422 and "every" in bad.text
    nope = c.post("/v1/triggers", headers=H, json={"action_type": "batch_rerun", "action_config": {}, "trigger_type": "cron",
                                                   "schedule_config": {"cron_expression": "0 2 * * *"}})
    assert nope.status_code == 422 and "not available in minipeek" in nope.text
    t = c.post("/v1/triggers", headers=H, json={"action_type": "cluster", "action_config": {"cluster_id": "k"},
                                                "trigger_type": "cron", "schedule_config": {"cron_expression": "0 2 * * *"}}).json()
    assert t["schedule_config"] == {"cron_expression": "0 2 * * *", "timezone": "UTC"} and t["next_scheduled_at"]
    run = c.post(f"/v1/triggers/{t['trigger_id']}/execute", headers=H).json()
    assert run["status"] == "COMPLETED" and run["task_id"] == ns.get("clusters", cl["cluster_id"])["last_run"]["run_id"]
    # the same record through the cluster triggers route, as Cloud stores it
    view = c.get(f"/v1/clusters/triggers/{t['trigger_id']}", headers=H).json()
    assert view["cluster_id"] == cl["cluster_id"] and view["execution_count"] == 1
    assert c.get("/v1/triggers", headers=H).json()["total"] == 1
    assert c.post(f"/v1/triggers/{t['trigger_id']}/pause", headers=H).json()["status"] == "paused"
    assert c.delete(f"/v1/triggers/{t['trigger_id']}", headers=H).json()["status"] == "disabled"


MIXPEEK = os.environ.get("MINIPEEK_MIXPEEK_REPO")


@pytest.mark.skipif(not MIXPEEK, reason="needs a Mixpeek checkout (MINIPEEK_MIXPEEK_REPO)")
def test_the_measures_equal_mixpeeks():
    """volume() and js_divergence() against Mixpeek's own evaluate_volume and jensen_shannon_divergence, in Mixpeek's
    venv (its mvs package shadows minipeek's in one process)."""
    cases = [(10, 14, 0.5, "document_count"), (10, 15, 0.5, "document_count"), (0, 3, 0.2, "document_count_percent"),
             (100, 140, 50, "document_count"), (100, 150, 50, "document_count"), (5, 5, 1, "bogus")]
    dists = [({"a": 0.8, "b": 0.2}, {"a": 0.3, "b": 0.7}), ({"a": 1.0}, {"b": 1.0}), ({"a": 0.5, "b": 0.5}, {"a": 0.5, "b": 0.5})]
    code = f"""
import json
from shared.triggers.conditions.volume import evaluate_volume
from shared.triggers.conditions.drift.evaluator import jensen_shannon_divergence
v=[evaluate_volume(b,c,t,m) for b,c,t,m in {cases!r}]
print(json.dumps({{"volume": [[x.growth, x.exceeds_threshold, x.metric_type] for x in v],
                  "js": [jensen_shannon_divergence(p, q) for p, q in {dists!r}]}}))
"""
    server = Path(MIXPEEK) / "server"
    py = server / ".venv" / "bin" / "python"
    out = subprocess.run([str(py if py.exists() else sys.executable), "-c", code], cwd=server, capture_output=True,
                         text=True, timeout=300, env={**os.environ, "PYTHONPATH": str(server)})
    assert out.returncode == 0, out.stderr[-2000:]
    theirs = json.loads(out.stdout.strip().splitlines()[-1])
    ours = [triggers.volume(b, c, t, m) for b, c, t, m in cases]
    assert [[x["growth"], x["exceeds_threshold"], x["metric_type"]] for x in ours] == theirs["volume"]
    assert [triggers.js_divergence(p, q) for p, q in dists] == pytest.approx(theirs["js"], abs=1e-9)


def test_triggers_round_trip_through_a_manifest(env, home):
    """apply: name refs resolved as Mixpeek resolves them; export: ids back to names, deleted triggers left out; the
    exported manifest re-applies elsewhere with the same triggers."""
    svc, ns, c, add = env
    add([f"note {i}" for i in range(6)])
    svc.create_cluster(ns, {"cluster_name": "k", "collection_ids": ["notes_c"], "feature_uri": URI,
                            "algorithm": {"name": "kmeans", "parameters": {"n_clusters": 2}}})
    r = svc.apply_manifest("""version: '1.0'
namespaces: [{name: tg}]
triggers:
- {name: nightly, namespace: tg, action_type: cluster, action_config: {cluster: k}, trigger_type: cron,
   schedule_config: {cron_expression: '0 2 * * *', timezone: UTC}}
- {name: relabel, namespace: tg, action_type: taxonomy_enrichment, action_config: {taxonomy: topic, collection: notes_c},
   trigger_type: conditional, schedule_config: {condition_type: drift, threshold: 0.3, metric: js_divergence}}
- {name: on_notes, namespace: tg, action_type: cluster, action_config: {cluster: k}, trigger_type: event,
   schedule_config: {event_type: documents_added, event_threshold: 5, collection: notes_c}}
""")
    got = {x["name"]: x for x in r["resources"] if x["resource_type"] == "trigger"}
    assert {k: v["status"] for k, v in got.items()} == {"nightly": "created", "relabel": "created", "on_notes": "created"}, r
    rec = ns.get("triggers", got["relabel"]["resource_id"])
    assert rec["action_config"] == {"taxonomy_id": ns.find("taxonomies", "topic")["taxonomy_id"],
                                    "collection_id": ns.find("collections", "notes_c")["collection_id"]}
    assert ns.get("triggers", got["on_notes"]["resource_id"])["schedule_config"]["collection_id"].startswith("col_")
    c.delete(f"/v1/triggers/{got['nightly']['resource_id']}", headers=H)

    from minipeek import manifest
    import yaml

    text = manifest.export(svc, ns, seed=False)
    out = {t["name"]: t for t in yaml.safe_load(text)["triggers"]}
    assert set(out) == {"relabel", "on_notes"}  # the deleted one is no part of the namespace
    assert out["relabel"]["action_config"] == {"taxonomy": "topic", "collection": "notes_c"}
    assert out["on_notes"]["schedule_config"]["collection"] == "notes_c"
    again = svc.apply_manifest(text, params={"namespace": "tg2"})
    assert all(x["status"] == "created" for x in again["resources"] if x["resource_type"] == "trigger"), again
    ns2 = svc.ns("tg2")
    rel = next(t for t in ns2.list("triggers") if t["name"] == "relabel")
    assert rel["action_config"]["collection_id"] == ns2.find("collections", "notes_c")["collection_id"] != \
        ns.find("collections", "notes_c")["collection_id"]
    if MIXPEEK:  # and Mixpeek's own parser takes the exported triggers
        server = Path(MIXPEEK) / "server"
        code = ("import sys,json; from shared.manifest.parser import parse_manifest; "
                "m=parse_manifest(sys.stdin.read()); print(json.dumps([t.name for t in m.triggers]))")
        p = subprocess.run([sys.executable, "-c", code], input=text, cwd=server, capture_output=True, text=True,
                           timeout=300, env={**os.environ, "PYTHONPATH": str(server)})
        assert p.returncode == 0, p.stderr[-2000:]
        assert sorted(json.loads(p.stdout.strip().splitlines()[-1])) == ["on_notes", "relabel"]


def test_taxonomy_execute_tests_samples_and_writes_nothing(env):
    """Cloud's taxonomy execute is a test on sample documents: it answers labels and saves nothing; apply-taxonomy
    writes."""
    svc, ns, c, add = env
    add(["dogs cats puppies", "stock market prices"])
    tax = ns.find("taxonomies", "topic")
    cid = ns.find("collections", "notes_c")["collection_id"]
    before = [dict(d) for d in ns.rows("collections", cid)]
    r = c.post(f"/v1/taxonomies/{tax['taxonomy_id']}/execute", headers=H, json={"source_collection_id": "notes_c"}).json()
    assert set(r) == {"stats", "results", "matches"} and r["stats"]["source_documents"] == 2
    assert ns.rows("collections", cid) == before
    assert c.post(f"/v1/taxonomies/{tax['taxonomy_id']}/execute", headers=H, json={}).status_code == 422


def test_reapplied_manifest_repoints_triggers_at_a_recreated_cluster(home):
    """A cluster recreated under a new id: re-applying the manifest points its triggers at the new one, so the
    export names the cluster, not a stale id Cloud refuses."""
    from pathlib import Path

    import yaml

    from minipeek.service import Service

    text = (Path(__file__).resolve().parents[1] / "examples" / "lifecycle.manifest.yaml").read_text()
    svc = Service()
    assert svc.apply_manifest(text)["success"]
    name = yaml.safe_load(text)["parameters"][0]["default"]
    ns = svc.ns(name)
    old = ns.list("clusters")[0]
    ns.delete("clusters", old["cluster_id"])
    assert svc.apply_manifest(text)["success"]
    new = ns.list("clusters")[0]
    assert new["cluster_id"] != old["cluster_id"]
    for t in yaml.safe_load(svc.export_manifest(ns))["triggers"]:
        if t["action_type"] == "cluster":
            assert t["action_config"]["cluster"] == new["cluster_name"]
