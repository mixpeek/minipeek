"""Signals recorded in minipeek itself, as Mixpeek records them (Ethan, 12-08: "minipeek should just be a minimal
mixpeek for fast iteration"): search, act on results, and read the signals back as examples, with no Mixpeek."""

import json
from pathlib import Path

from minipeek import signal_store as ss
from minipeek import signals, simulate
from minipeek.service import Service

EX = Path(__file__).resolve().parents[1] / "examples"


def _notes(home):
    svc = Service()
    r = svc.apply_manifest((EX / "notes.manifest.yaml").read_text())
    assert r.get("success"), r
    ns = svc.ns("notes-demo")
    labels = json.loads((EX / "notes.labels.json").read_text())
    qs = [{"query": q["query_input"]["query"], "expect": q["relevant_documents"]} for q in labels["queries"]]
    return svc, ns, qs


def test_simulated_clicks_come_back_as_examples(home):
    svc, ns, qs = _notes(home)
    rep = simulate.run(svc, ns, "search", qs, k=10, field="note_id", annotate=True)
    assert rep["clicks"] > 0 and rep["annotations"] >= rep["clicks"]
    rows = ss.rows(ns, ss.INTERACTIONS)
    # Mixpeek's row: the result's document, the types, the query snapshot, the execution
    r = rows[0]
    assert r["interaction_type"] == ["click"] and r["feature_id"] and r["execution_id"]
    assert r["metadata"]["query_snapshot"]["query"] and r["signal_type"] == "retriever_interaction"
    ex, srep = signals.from_namespace(ns, relevance_field="note_id")
    got = {e["query"]: set(e["expect"]) for e in ex}
    clicked = {q["query"] for q in qs if got.get(q["query"])}
    assert clicked and all(got[q] <= set(next(x["expect"] for x in qs if x["query"] == q)) for q in clicked)
    assert srep["interactions"] == rep["clicks"]


def test_the_same_signals_read_from_a_mvs_export(home, tmp_path):
    """MVS is portable: the namespace exported as .mvs gives the same examples, as a Mixpeek export would."""
    from minipeek.mvs_import import export

    svc, ns, qs = _notes(home)
    simulate.run(svc, ns, "search", qs, k=10, field="note_id")
    direct = {e["query"]: sorted(e["expect"]) for e in signals.from_namespace(ns, relevance_field="note_id")[0]}
    d = export(ns, svc.export_manifest(ns, seed=False), str(tmp_path / "mvs"))
    via = {e["query"]: sorted(e["expect"]) for e in signals.from_mvs(str(d), relevance_field="note_id")[0]}
    assert via == direct and via


def test_signal_collections_stay_out_of_the_manifest(home):
    svc, ns, qs = _notes(home)
    simulate.run(svc, ns, "search", qs[:3], k=5, field="note_id")
    m = svc.export_manifest(ns, seed=False)
    assert "mxp_retriever_interactions" not in m and "mxp_document_annotations" not in m
    assert any(c["collection_name"] == ss.INTERACTIONS for c in ns.list("collections"))


def test_the_api_takes_interactions_and_annotations(home):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app

    svc, ns, qs = _notes(home)
    c = TestClient(create_app(svc.store))
    h = {"X-Namespace": "notes-demo"}
    res = c.post("/v1/retrievers/search/execute", json={"inputs": {"query": qs[0]["query"]}}, headers=h).json()
    doc = res["documents"][0]
    r = c.post("/v1/retrievers/interactions", json={"feature_id": doc["document_id"], "interaction_type": ["click"],
                                                    "position": 0, "execution_id": res["execution_id"]}, headers=h)
    assert r.status_code == 200 and r.json()["interaction_id"].startswith("int_")
    # the query comes from the execution when the client sends no snapshot, as Mixpeek joins it
    got = c.post("/v1/retrievers/interactions/list", json={}, headers=h).json()["results"]
    assert got[0]["metadata"]["query_snapshot"] == {"query": qs[0]["query"]}
    assert c.post("/v1/retrievers/interactions", json={"feature_id": "x", "interaction_type": ["stare"]}, headers=h).status_code == 422
    a = c.post("/v1/annotations", json={"document_id": doc["document_id"], "label": "relevant",
                                        "payload": {"query_input": {"query": qs[0]["query"]}}}, headers=h)
    assert a.status_code == 200 and a.json()["target_document_id"] == doc["document_id"]
    assert c.post("/v1/annotations/list", json={}, headers=h).json()["pagination"]["total"] == 1


def test_an_interaction_export_imports(home):
    svc, ns, qs = _notes(home)
    res = svc.execute(ns, "search", {"inputs": {"query": qs[0]["query"]}})
    rows = [{"signal_type": "retriever_interaction", "feature_id": res["documents"][0]["document_id"],
             "interaction_type": ["purchase"], "metadata": {"query_snapshot": {"query": qs[0]["query"]}}}]
    assert simulate.import_rows(ns, rows) == {"interactions": 1, "annotations": 0}
    ex, _ = signals.from_namespace(ns, relevance_field="note_id")
    assert [e["query"] for e in ex] == [qs[0]["query"]]
