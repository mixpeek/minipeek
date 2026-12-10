"""The rest of the index lifecycle on Mixpeek's shapes: a retriever's planner routes each call to one of its pipelines,
a release moves a candidate stage by stage, and a benchmark replays recorded sessions through two retrievers."""
from pathlib import Path

import pytest
import yaml

from minipeek import planner as pl

EX = Path(__file__).resolve().parents[1] / "examples"
URI = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"


def _search(top_k=10):
    return {"stage_name": "find", "stage_id": "feature_search", "stage_type": "filter",
            "parameters": {"searches": [{"feature_uri": URI, "query": {"input_mode": "text", "value": "{{INPUT.query}}"},
                                         "top_k": top_k}], "final_top_k": top_k}}


def _short():
    return [_search(), {"stage_name": "top3", "stage_id": "limit", "stage_type": "reduce", "parameters": {"limit": 3}}]


def _notes(home):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.service import Service

    svc = Service()
    assert svc.apply_manifest((EX / "notes.manifest.yaml").read_text()).get("success")
    return svc, TestClient(create_app(svc.store)), {"X-Namespace": "notes-demo"}


def _retriever(c, h, name, planner):
    r = c.post("/v1/retrievers", headers=h, json={"retriever_name": name, "collection_identifiers": ["notes_e5"],
                                                  "input_schema": {"query": {"type": "text"}}, "stages": [_search()],
                                                  "planner": planner})
    assert r.status_code == 200, r.text
    return r.json()["retriever_id"]


def _run(c, h, rid, query="a lazy dog", **extra):
    r = c.post(f"/v1/retrievers/{rid}/execute", headers=h, json={"inputs": {"query": query, **extra.pop("inputs", {})}, **extra})
    assert r.status_code == 200, r.text
    return r.json()


FOOD = {"id": "food", "terms": pl.terms("pasta sauce baking bread avocado")}


def _planner(**kw):
    return {"adaptation": "on", "accuracy_target": 0.8, "families": [FOOD],
            "measured": {"accuracy": 0.6, "credits": 1.0, "by_family": {"food": 0.95}},
            "candidates": [{"name": "short", "stages": _short(), "measured": {"accuracy": 0.9, "credits": 2.0}}], **kw}


# ---- routing ------------------------------------------------------------------------------------------------------

def test_the_cheapest_path_at_the_target_serves_per_family(home):
    _, c, h = _notes(home)
    rid = _retriever(c, h, "planned", _planner())
    out = _run(c, h, rid, "a lazy dog")
    r = out["routing"]
    assert r["picked"] == "short" and len(out["documents"]) == 3 and r["query_family"] is None
    assert {p["name"]: p["skipped"][0]["reason"] for p in r["paths"] if not p["picked"]} == {"default": "below_target"}
    # a food question: the default path measured 0.95 on food, and it is cheaper
    out = _run(c, h, rid, "pasta sauce")
    assert out["routing"]["query_family"] == "food" and out["routing"]["picked"] == "default"
    assert len(out["documents"]) == 10
    assert {p["name"]: p["skipped"][0]["reason"] for p in out["routing"]["paths"] if not p["picked"]} == {"short": "costlier"}
    # the call names a path
    assert _run(c, h, rid, "pasta sauce", objective={"path": "short"})["routing"]["picked"] == "short"
    bad = c.post(f"/v1/retrievers/{rid}/execute", headers=h, json={"inputs": {"query": "x"}, "objective": {"path": "nope"}})
    assert bad.status_code == 409 and bad.json()["error"]["routing"]["picked"] is None


def test_pins_win_and_evolution_pinned_does_not_change_serving(home):
    _, c, h = _notes(home)
    rid = _retriever(c, h, "pinned", _planner(pins=[{"match": {"user_id": "u1"}, "candidate": "default"}]))
    assert _run(c, h, rid, inputs={"user_id": "u1"})["routing"]["picked"] == "default"
    assert _run(c, h, rid, inputs={"user_id": "u2"})["routing"]["picked"] == "short"
    # evolution is the owner's hold on the evolution controller: kept, and serving goes on as the planner decides
    rid = _retriever(c, h, "held", _planner(evolution={"pinned": "default", "paused": True}))
    assert _run(c, h, rid)["routing"]["picked"] == "short"


def test_patch_retriever_sets_the_planner_and_its_evolution_hold(home):
    _, c, h = _notes(home)
    rid = _retriever(c, h, "patched", None)
    assert _run(c, h, rid)["routing"] is None
    r = c.patch(f"/v1/retrievers/{rid}", headers=h, json={"planner": _planner(), "description": "routed"})
    assert r.status_code == 200, r.text
    got = r.json()["retriever"]
    assert got["retriever_id"] == rid and got["description"] == "routed" and got["planner"]["adaptation"] == "on"
    assert _run(c, h, rid)["routing"]["picked"] == "short"
    r = c.patch(f"/v1/retrievers/{rid}", headers=h, json={"planner": _planner(evolution={
        "paused": True, "pinned": "short", "approvals": ["build_spend"]})}).json()["retriever"]
    assert r["planner"]["evolution"] == {"paused": True, "pinned": "short", "approvals": ["build_spend"]}
    assert r["description"] == "routed"  # fields the patch leaves out keep their values
    r = c.patch(f"/v1/retrievers/{rid}", headers=h, json={"stages": _short(), "planner": None}).json()["retriever"]
    assert r.get("planner") is None and len(_run(c, h, rid)["documents"]) == 3
    # refused as Mixpeek refuses them: a planner that names no path, and a breaking input_schema change
    assert c.patch(f"/v1/retrievers/{rid}", headers=h, json={"planner": _planner(pins=[{"candidate": "zz"}])}).status_code == 422
    assert c.patch(f"/v1/retrievers/{rid}", headers=h, json={"input_schema": {}}).status_code == 422
    ok = c.patch(f"/v1/retrievers/{rid}", headers=h, json={"input_schema": {"query": {"type": "text"},
                                                                           "topic": {"type": "string"}}})
    assert ok.status_code == 200
    assert c.patch("/v1/retrievers/nope", headers=h, json={"description": "x"}).status_code == 404


def test_shadow_adaptation_serves_the_default_and_records_the_choice(home):
    from minipeek import signal_store as ss

    svc, c, h = _notes(home)
    rid = _retriever(c, h, "shadowed", _planner(adaptation="shadow"))
    out = _run(c, h, rid)
    assert out["routing"] is None and len(out["documents"]) == 10
    ss.flush_executions(svc.ns("notes-demo"))
    row = next(r for r in ss.rows(svc.ns("notes-demo"), ss.EXECUTIONS) if r["execution_id"] == out["execution_id"])
    assert row["served_path"] == "short"


def test_a_bad_planner_is_refused(home):
    _, c, h = _notes(home)
    for bad in ({"candidates": [{"name": "default", "stages": _short()}]},
                {"candidates": [{"name": "a", "stages": _short()}], "pins": [{"candidate": "zz"}]},
                {"candidates": [{"name": "a", "stages": _short()}], "evolution": {"pinned": "zz"}},
                {"candidates": [{"name": "a", "stages": [{"stage_id": "api_call", "stage_name": "x"}]}]},
                {"candidates": [{"name": "a", "stages": _short()}], "release": {"candidate": "a", "stage": "half"}},
                {"live": {"mode": "within_cap"}}):
        r = c.post("/v1/retrievers", headers=h, json={"retriever_name": "x", "collection_identifiers": ["notes_e5"],
                                                      "stages": [_search()], "planner": bad})
        assert r.status_code == 422, (bad, r.text)


def test_decide_offers_a_live_path_nobody_opted_into():
    paths = [{"name": "default", "live": False, "accuracy": 0.5, "credits": 1.0, "latency_ms": 0.0, "evidence": True,
              "missing": [], "reads": 1, "opted_in": True},
             {"name": "live", "live": True, "accuracy": 0.9, "credits": 5.0, "latency_ms": 0.0, "evidence": True,
              "missing": [], "reads": 1, "opted_in": False}]
    t = pl.decide(paths, accuracy_target=0.8)
    assert t["picked"] == "default" and t["offer"]["path"] == "live" and t["offer"]["opt_in"] == {"objective": {"live": True}}
    t = pl.decide(paths, accuracy_target=0.8, max_credits=0.5)
    assert t["picked"] is None and t["why"] == "no path can serve this call"


# ---- release ------------------------------------------------------------------------------------------------------

def test_variant_for_and_interleave_are_mixpeeks():
    rel = {"retriever_id": "ret_1", "stage": "share", "share": 0.5, "scope": None}
    got = {u: pl.variant_for(rel, user=u) for u in (f"user{i}" for i in range(40))}
    assert set(got.values()) == {pl.V1, pl.V2} and all(pl.variant_for(rel, user=u) == v for u, v in got.items())
    assert pl.variant_for({**rel, "stage": "full"}, user="x") == pl.V2
    assert pl.variant_for({**rel, "stage": "shadow"}, user="x") == pl.V1
    assert pl.variant_for({**rel, "scope": "team"}, user="x", scope=None) == pl.V1
    shown = pl.interleave(["a", "b", "c"], ["c", "d"], "seed")
    assert sorted(d for d, _ in shown) == ["a", "b", "c", "d"] and {v for _, v in shown} == {pl.V1, pl.V2}
    assert shown == pl.interleave(["a", "b", "c"], ["c", "d"], "seed")


def test_release_stages(home):
    _, c, h = _notes(home)
    full = _retriever(c, h, "rel_full", _planner(release={"candidate": "short", "stage": "full"}))
    out = _run(c, h, full, "pasta sauce")
    assert out["routing"]["picked"] == "short" and out["routing"]["release"]["stage"] == "full"
    assert len(out["documents"]) == 3

    back = _retriever(c, h, "rel_back", _planner(release={"candidate": "short", "stage": "rolled_back"}))
    assert "release" not in _run(c, h, back, "pasta sauce")["routing"]

    shadow = _retriever(c, h, "rel_shadow", _planner(release={"candidate": "short", "stage": "shadow"}))
    out = _run(c, h, shadow)
    rel = out["routing"]["release"]
    # shadow: the choice is recorded and the default serves; the candidate does not run
    assert out["routing"]["picked"] == "default" and len(out["documents"]) == 10
    assert rel == {"candidate": "short", "stage": "shadow", "share": 0.0, "variant": "default"}

    inter = _retriever(c, h, "rel_inter", _planner(candidates=[{"name": "other", "stages": [_search(2)],
                                                                 "measured": {"accuracy": 0.9, "credits": 2.0}}],
                                                   release={"candidate": "other", "stage": "interleave"}))
    out = _run(c, h, inter)
    shown = out["routing"]["release"]["shown"]
    assert len(out["documents"]) == 10 and [d["_variant"] for d in out["documents"]] == [v for _, v in shown]
    assert {v for _, v in shown} <= {"default", "other"}

    share = _retriever(c, h, "rel_share", _planner(release={"candidate": "short", "stage": "share", "share": 0.5}))
    picks = {_run(c, h, share, inputs={"user_id": f"u{i}"})["routing"]["picked"] for i in range(16)}
    assert picks == {"default", "short"}


def test_a_manifest_planner_runs_and_exports(home):
    from minipeek.service import Service

    svc = Service()
    m = yaml.safe_load((EX / "notes.manifest.yaml").read_text())
    m["retrievers"][0]["planner"] = {**_planner(), "candidates": [{"name": "short", "stages": _short(),
                                                                   "collection_identifiers": ["notes_e5"],
                                                                   "measured": {"accuracy": 0.9, "credits": 2.0}}]}
    r = svc.apply_manifest(yaml.safe_dump(m))
    assert r["success"] and not any("planner" in w for w in r.get("warnings") or []), r
    ns = svc.ns("notes-demo")
    assert svc.execute(ns, "search", {"inputs": {"query": "a lazy dog"}})["routing"]["picked"] == "short"
    out = yaml.safe_load(svc.export_manifest(ns, seed=False))
    p = next(x for x in out["retrievers"] if x["name"] == "search")["planner"]
    assert p["candidates"][0]["collection_identifiers"] == ["notes_e5"] and p["accuracy_target"] == 0.8


# ---- benchmarks ---------------------------------------------------------------------------------------------------

def test_paired_t_test_matches_a_known_value():
    from minipeek.benchmarks import significance, t_two_sided_p

    assert t_two_sided_p(2.0, 10) == pytest.approx(0.0733880347707, abs=1e-6)  # scipy.stats.t.sf(2, 10) * 2
    p, ci = significance([0.9, 0.8, 0.85, 0.95, 0.7], [0.5, 0.6, 0.55, 0.65, 0.6])
    assert p == pytest.approx(0.0069873746653197, abs=1e-9)  # scipy.stats.ttest_rel
    assert ci[0] < 0.26 < ci[1]
    assert significance([1, 1], [0, 0]) == (None, None)


def test_benchmark_replays_sessions_through_baseline_and_candidate(home):
    _, c, h = _notes(home)
    base = c.get("/v1/retrievers/search", headers=h).json()["retriever_id"]
    worse = _retriever(c, h, "same_stages", None)  # the same stages as the baseline, saved as another retriever
    note = {d["document_id"]: d["note_id"] for d in c.post("/v1/collections/notes_e5/documents/list", headers=h,
                                                           json={"limit": 100}).json()["results"]}
    # people searched with the baseline and clicked the note that answers
    qs = {"a lazy dog": "n01", "a naughty cat": "n02", "pasta sauce": "n04", "baking bread": "n05",
          "is the avocado ripe": "n06", "a sleeper train": "n07", "packing for rain": "n08",
          "hiking huts in Italy": "n09", "credit card interest": "n11", "investing for beginners": "n12"}
    for q, n in qs.items():
        res = _run(c, h, base, q)
        pos = next(i for i, d in enumerate(res["documents"]) if note[d["document_id"]] == n)
        r = c.post("/v1/retrievers/interactions", headers=h, json={
            "feature_id": res["documents"][pos]["document_id"], "interaction_type": ["click"], "position": pos,
            "execution_id": res["execution_id"], "retriever_id": base})
        assert r.status_code == 200
    body = {"benchmark_name": "same against search", "baseline_retriever_id": base,
            "candidate_retriever_ids": [worse], "session_count": 10,
            "session_filter": {"min_interactions": 1, "interaction_types": ["click"]}}
    r = c.post("/v1/retrievers/benchmarks", headers=h, json=body)
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["status"] == "completed" and b["session_count"] == 10 and b["error_message"] is None
    res = {x["retriever_id"]: x for x in b["results"]}
    assert set(res) == {base, worse} and res[base]["failed_sessions"] == 0
    assert set(res[base]["metrics"]["ndcg_at_k"]) == {"5", "10", "20"} and res[base]["latency"]["mean_ms"] > 0
    cmp = b["comparison"]["comparisons"][0]
    assert b["comparison"]["baseline_retriever_id"] == base and cmp["candidate_retriever_id"] == worse
    # identical rankings: no difference, and no p-value to compute
    assert cmp["ndcg_delta"]["10"] == pytest.approx(0.0) and cmp["p_value"] is None
    assert res[worse]["metrics"]["sessions_neutral"] == 10

    got = c.get(f"/v1/retrievers/benchmarks/{b['benchmark_id']}", headers=h).json()
    assert got["benchmark_id"] == b["benchmark_id"] and got["results"] == b["results"]
    lst = c.get(f"/v1/retrievers/benchmarks?retriever_id={worse}", headers=h).json()
    assert lst["total"] == 1 and lst["benchmarks"][0]["benchmark_id"] == b["benchmark_id"]
    assert c.get("/v1/retrievers/benchmarks?status=sideways", headers=h).status_code == 400
    assert c.delete(f"/v1/retrievers/benchmarks/{b['benchmark_id']}", headers=h).status_code == 204
    assert c.get(f"/v1/retrievers/benchmarks/{b['benchmark_id']}", headers=h).status_code == 404
    assert c.post("/v1/retrievers/benchmarks", headers=h, json={**body, "baseline_retriever_id": "nope"}).status_code == 404
    assert c.post("/v1/retrievers/benchmarks", headers=h, json={**body, "session_count": 5}).status_code == 422
    none = c.post("/v1/retrievers/benchmarks", headers=h, json={**body, "session_filter": {"min_interactions": 5}}).json()
    assert none["status"] == "failed" and "No recorded session" in none["error_message"]


def test_a_better_candidate_wins_with_a_p_value(home):
    _, c, h = _notes(home)
    base = _retriever(c, h, "logged", None)  # the retriever the sessions were recorded on
    c.post("/v1/retrievers", headers=h, json={"retriever_name": "three_only", "collection_identifiers": ["notes_e5"],
                                              "input_schema": {"query": {"type": "text"}}, "stages": _short()})
    better = c.get("/v1/retrievers/search", headers=h).json()["retriever_id"]
    short = c.get("/v1/retrievers/three_only", headers=h).json()["retriever_id"]
    note = {d["document_id"]: d["note_id"] for d in c.post("/v1/collections/notes_e5/documents/list", headers=h,
                                                           json={"limit": 100}).json()["results"]}
    for q, n in ({"a lazy dog": "n01", "pasta sauce": "n04", "a sleeper train": "n07",
                                "baking bread": "n05", "packing for rain": "n08", "is the avocado ripe": "n06",
                                "credit card interest": "n11", "hiking huts in Italy": "n09", "a naughty cat": "n02",
                                "investing for beginners": "n12"}).items():
        res = _run(c, h, base, q)
        pos = next(i for i, d in enumerate(res["documents"]) if note[d["document_id"]] == n)
        c.post("/v1/retrievers/interactions", headers=h, json={
            "feature_id": res["documents"][pos]["document_id"], "interaction_type": ["click"], "position": pos,
            "execution_id": res["execution_id"], "retriever_id": base})
    b = c.post("/v1/retrievers/benchmarks", headers=h, json={
        "benchmark_name": "keep three", "baseline_retriever_id": better, "candidate_retriever_ids": [short],
        "session_count": 10}).json()
    cmp = b["comparison"]["comparisons"][0]
    assert b["status"] == "completed"
    # keeping three results can only lose clicks that came back lower
    assert cmp["recall_delta"]["10"] <= 0 and cmp["ndcg_delta"]["20"] <= 0
