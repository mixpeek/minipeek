"""The annotation part of Mixpeek's index lifecycle, on Mixpeek's shapes: annotations (bulk create/update/delete, list
with retriever_id, target_kind and as_of), a dataset frozen from them (from_annotations), and an evaluation run on it."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from minipeek.annotations import annotation_source, queries_from_annotations

EX = Path(__file__).resolve().parents[1] / "examples"


def _a(aid, doc, label, q="dogs", actor="u1", t=0, **kw):
    return {"annotation_id": aid, "document_id": doc, "label": label, "actor_id": actor,
            "payload": {"query_input": {"query": q}}, "updated_at": f"2026-01-01T00:00:{t:02d}+00:00", **kw}


def _src(**kw):
    return annotation_source({"as_of": "2026-02-01T00:00:00Z", **kw})


# ---- queries_from_annotations: the port of Mixpeek's pure function -------------------------------------------------

def test_latest_label_wins_and_skips_without_query_input():
    anns = [_a("a1", "d1", "relevant", t=1), _a("a2", "d1", "irrelevant", t=2), _a("a3", "d2", "relevant", t=3),
            {"annotation_id": "a4", "document_id": "d9", "label": "relevant", "updated_at": "x"}]
    qs, meta = queries_from_annotations(anns, _src())
    assert [q["relevant_documents"] for q in qs] == [["d2"]]
    assert qs[0]["query_input"] == {"query": "dogs"} and qs[0]["query_id"].startswith("q_")
    assert meta["skipped_without_query_input"] == 1 and meta["judged"][qs[0]["query_id"]] == ["d1", "d2"]
    assert meta["annotations_read"] == 4 and "min_sources" not in meta


def test_min_sources_counts_distinct_sources_by_their_latest_label():
    anns = [_a("a1", "d1", "relevant", actor="u1", t=1), _a("a2", "d1", "relevant", actor="u2", t=2),
            _a("a3", "d2", "relevant", actor="u1", t=3), _a("a4", "d2", "relevant", actor="u2", t=4),
            _a("a5", "d2", "irrelevant", actor="u2", t=5)]
    qs, meta = queries_from_annotations(anns, _src(min_sources=2))
    assert qs[0]["relevant_documents"] == ["d1"]
    assert meta["decided_by"][qs[0]["query_id"]] == {"d1": "2 of 2 sources", "d2": "1 of 2 sources"}
    # source_field reads a dotted path; a value missing there makes the annotation its own source
    anns = [_a("b1", "d1", "relevant", metadata={"provenance": {"author": "x"}}, t=1),
            _a("b2", "d1", "relevant", metadata={"provenance": {"author": "x"}}, t=2),
            _a("b3", "d1", "relevant", t=3)]
    qs, _ = queries_from_annotations(anns, _src(min_sources=2, source_field="metadata.provenance.author"))
    assert qs[0]["relevant_documents"] == ["d1"]


def test_or_reviewed_lets_a_review_decide():
    anns = [_a("a1", "d1", "relevant", actor="u1", t=1),
            _a("a2", "d1", "irrelevant", actor="boss", metadata={"reviewed": True}, t=2),
            _a("a3", "d2", "relevant", actor="u1", t=3),
            _a("a4", "d2", "relevant", actor="boss", metadata={"reviewed": True}, t=4)]
    qs, meta = queries_from_annotations(anns, _src(min_sources=3, or_reviewed=True))
    assert qs[0]["relevant_documents"] == ["d2"]
    assert meta["decided_by"][qs[0]["query_id"]] == {"d1": "reviewed", "d2": "reviewed"}


def test_expected_adds_a_missing_result_and_spans_and_regions_are_kept():
    anns = [_a("a1", "d1", "missing", target={"expected": True}, t=1),
            _a("a2", "d2", "relevant", target={"span": {"start_s": 1.0, "end_s": 4.0}}, t=2),
            _a("a3", "d3", "relevant", target={"region": {"page": 2, "bbox": [0.1, 0.1, 0.5, 0.5]}}, t=3),
            _a("a4", "d4", "irrelevant", target={"span": {"start_s": 1.0, "end_s": 2.0}}, t=4)]
    qs, meta = queries_from_annotations(anns, _src())
    q = qs[0]
    assert q["relevant_documents"] == ["d1", "d2", "d3"]
    assert meta["spans"][q["query_id"]] == {"d2": [[1.0, 4.0]], "d3": [{"page": 2, "bbox": [0.1, 0.1, 0.5, 0.5]}]}
    # entity object: the result is the object the document came from
    anns = [_a("b1", "d1", "relevant", target={"object_id": "o1"}), _a("b2", "d2", "relevant")]
    qs, _ = queries_from_annotations(anns, _src(entity="object"))
    assert qs[0]["relevant_documents"] == ["d2", "o1"]


def test_a_query_with_nothing_relevant_is_a_no_answer_query():
    anns = [_a("a1", "d1", "relevant", q="dogs"), _a("a2", "d2", "not_relevant", q="unicorns"),
            _a("a3", "exe_1", "no_answer", q="unicorns", execution_id="exe_1"),
            _a("a4", "d4", "not_relevant", q="griffins")]
    qs, meta = queries_from_annotations(anns, _src())
    assert [q["query_input"] for q in qs] == [{"query": "dogs"}]
    assert meta["no_answer_query_count"] == 2 and meta["no_answer_marked_count"] == 1
    na = {n["query_input"]["query"]: n for n in meta["no_answer_queries"]}
    # "nothing fits" marks the query and is not a judged result
    assert na["unicorns"]["judged"] == ["d2"] and na["unicorns"]["marked"] is True
    # only a not-relevant result: the right answer may never have been shown, so it is unmarked
    assert na["griffins"]["judged"] == ["d4"] and na["griffins"]["marked"] is False


def test_annotation_source_refuses_what_mixpeek_refuses():
    for bad in ({}, {"as_of": "2026-01-01T00:00:00Z", "entity": "frame"},
                {"as_of": "2026-01-01T00:00:00Z", "relevant_labels": []},
                {"as_of": "2026-01-01T00:00:00Z", "min_sources": 0},
                {"as_of": "2026-01-01T00:00:00Z", "nope": 1}):
        with pytest.raises(ValueError):
            annotation_source(bad)


# ---- the HTTP API --------------------------------------------------------------------------------------------------

def _notes(home):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.service import Service

    svc = Service()
    assert svc.apply_manifest((EX / "notes.manifest.yaml").read_text()).get("success")
    return TestClient(create_app(svc.store)), {"X-Namespace": "notes-demo"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def test_bulk_takes_mixpeeks_body_and_the_earlier_one(home):
    c, h = _notes(home)
    rid = c.get("/v1/retrievers/search", headers=h).json()["retriever_id"]
    r = c.post("/v1/annotations/bulk", headers=h, json={"create": [
        {"document_id": "d1", "label": "relevant", "retriever_id": rid, "execution_id": "exe_1", "target": {"rank": 1},
         "payload": {"query_input": {"query": "dogs"}}, "metadata": {"reviewed": True}, "collection_id": "col_x"},
        {"document_id": "d2", "label": "relevant", "target": {"rank": 1, "expected": True}},
        {"document_id": "d3", "label": "maybe", "execution_id": "exe_1"}]})
    assert r.status_code == 200, r.text
    out = r.json()
    assert (out["created_count"], out["failed_count"]) == (2, 1)
    assert [x["success"] for x in out["results"]] == [True, False, True]
    assert "expected (missing) result has no rank" in out["results"][1]["error"]
    a1, a3 = out["results"][0]["annotation_id"], out["results"][2]["annotation_id"]
    got = {a["annotation_id"]: a for a in c.post("/v1/annotations/list", headers=h, json={}).json()["results"]}
    one = got[a1]
    # Mixpeek's AnnotationModel: the judged document at document_id, target_kind derived from target and execution
    assert one["document_id"] == "d1" and one["collection_id"] == "col_x" and one["target"]["rank"] == 1
    assert one["target_kind"] == "rank" and got[a3]["target_kind"] == "execution"
    assert one["version"] == 1 and one["revisions"] == [] and one["retriever_id"] == rid and one["execution_id"] == "exe_1"
    assert one["payload"] == {"query_input": {"query": "dogs"}} and one["metadata"] == {"reviewed": True}
    assert one["target_document_id"] == "d1"  # minipeek's readers (signals.py, the tasks-file page) read this

    before = _now()
    time.sleep(0.01)
    r = c.post("/v1/annotations/bulk", headers=h, json={"update": [{"annotation_id": a1, "label": "not_relevant"},
                                                                   {"annotation_id": "ann_nope", "label": "x"}],
                                                        "delete": [a3, "ann_gone"]}).json()
    assert (r["updated_count"], r["deleted_count"], r["failed_count"]) == (1, 1, 2)
    now = c.post("/v1/annotations/list", headers=h, json={}).json()
    assert now["total_count"] == 1 and now["results"][0]["label"] == "not_relevant"
    assert now["results"][0]["version"] == 2 and now["results"][0]["revisions"][0]["prior"] == {"label": "relevant"}
    # as_of rebuilds the judgment as it stood
    then = c.post("/v1/annotations/list", headers=h, json={"as_of": before}).json()["results"]
    assert [(a["label"], a["version"]) for a in then] == [("relevant", 1)]
    assert c.post("/v1/annotations/list", headers=h, json={"as_of": "2000-01-01T00:00:00Z"}).json()["total_count"] == 0
    # filters
    assert c.post("/v1/annotations/list", headers=h, json={"retriever_id": "other"}).json()["total_count"] == 0
    assert c.post("/v1/annotations/list", headers=h, json={"target_kind": "rank"}).json()["total_count"] == 1
    assert c.post("/v1/annotations/list", headers=h, json={"target_kind": "sideways"}).status_code == 422
    assert len(c.post("/v1/annotations/list?skip=1&limit=5", headers=h, json={}).json()["results"]) == 0

    # the earlier body still works, and answers with the annotations too
    r = c.post("/v1/annotations/bulk", headers=h, json={"annotations": [{"document_id": "v1", "label": "relevant"}]}).json()
    assert r["created_count"] == 1 and r["count"] == 1 and r["annotations"][0]["document_id"] == "v1"
    assert c.post("/v1/annotations/bulk", headers=h, json={"annotations": [{"label": "x"}]}).status_code == 422


def _judge(c, h, rid, query, labels, none=False, task="t1"):
    """What the judge page's live mode sends for one query: one annotation per labelled result, and one
    execution-level no_answer annotation for "nothing fits"."""
    res = c.post(f"/v1/retrievers/{rid}/execute", headers=h, json={"inputs": {"query": query}}).json()
    docs = res["documents"]
    meta = {"reviewed": True, "task": task}
    create = [{"document_id": d["document_id"], "label": labels(d) if not none else "not_relevant",
               "payload": {"query_input": {"query": query}, "best": k == 0 and not none}, "metadata": meta,
               "retriever_id": rid, "execution_id": res["execution_id"], "target": {"rank": k + 1}}
              for k, d in enumerate(docs)]
    if none:
        create.append({"document_id": res["execution_id"], "label": "no_answer", "payload": {"query_input": {"query": query}},
                       "metadata": meta, "retriever_id": rid, "execution_id": res["execution_id"]})
    r = c.post("/v1/annotations/bulk", headers=h, json={"create": create}).json()
    assert r["failed_count"] == 0, r
    return docs


def test_judge_page_round_trip_freeze_and_evaluate(home, monkeypatch):
    monkeypatch.delenv("MINIPEEK_JUDGE_TASKS", raising=False)
    c, h = _notes(home)
    page = c.get("/ui/judge")
    assert page.status_code == 200 and "Freeze dataset" in page.text and "from_annotations" in page.text
    assert c.get("/ui/judge/tasks").status_code == 404  # no tasks file: the page opens in live mode
    rid = c.get("/v1/retrievers/search", headers=h).json()["retriever_id"]
    note = {d["document_id"]: d["note_id"] for d in c.post("/v1/collections/notes_e5/documents/list", headers=h,
                                                           json={"limit": 100}).json()["results"]}
    want = {"a lazy dog": "n01", "pasta sauce": "n04", "a sleeper train": "n07"}
    for q, n in want.items():
        _judge(c, h, rid, q, lambda d, n=n: "relevant" if note.get(d["document_id"]) == n else "not_relevant")
    _judge(c, h, rid, "submarine repair manual", None, none=True)
    # labels imported from elsewhere: provenance, never reviewed
    r = c.post("/v1/annotations/bulk", headers=h, json={"create": [
        {"document_id": next(k for k, v in note.items() if v == "n05"), "label": "partly", "retriever_id": rid,
         "payload": {"query_input": {"query": "baking bread"}}, "metadata": {"task": "t1", "provenance": {"author": "kim"}}}]})
    assert r.json()["created_count"] == 1
    imported = c.post("/v1/annotations/list", headers=h, json={"label": "partly"}).json()["results"][0]
    assert imported["metadata"]["provenance"]["author"] == "kim" and "reviewed" not in imported["metadata"]

    ds = c.post("/v1/retrievers/evaluations/datasets", headers=h, json={
        "dataset_name": "t1-frozen", "from_annotations": {"as_of": _now(), "retriever_id": rid,
                                                          "relevant_labels": ["relevant", "partly"]}})
    assert ds.status_code == 200, ds.text
    d = ds.json()
    assert d["query_count"] == 4 and d["metadata"]["source"] == "annotations"
    assert d["metadata"]["no_answer_query_count"] == 1 and d["metadata"]["no_answer_marked_count"] == 1
    assert d["metadata"]["no_answer_queries"][0]["marked"] is True
    assert d["metadata"]["no_answer_queries"][0]["query_input"] == {"query": "submarine repair manual"}
    assert {q["query_input"]["query"] for q in d["queries"]} == set(want) | {"baking bread"}
    # later annotations don't change a frozen dataset
    _judge(c, h, rid, "credit card interest", lambda d: "relevant")
    assert c.get("/v1/retrievers/evaluations/datasets/t1-frozen", headers=h).json()["query_count"] == 4
    # both sources, or neither, are refused as Mixpeek refuses them
    assert c.post("/v1/retrievers/evaluations/datasets", headers=h, json={"dataset_name": "x"}).status_code == 422
    assert c.post("/v1/retrievers/evaluations/datasets", headers=h, json={
        "dataset_name": "y", "from_annotations": {"as_of": "2000-01-01T00:00:00Z"}}).status_code == 422

    s = c.post(f"/v1/retrievers/{rid}/evaluations", headers=h, json={"dataset_name": "t1-frozen"})
    assert s.status_code == 202, s.text
    s = s.json()
    assert s["status"] == "completed" and s["task_type"] == "retriever.evaluation"
    assert c.get(f"/v1/tasks/{s['task_id']}").json()["status"] == "COMPLETED"
    ev = c.get(f"/v1/retrievers/{rid}/evaluations/{s['evaluation_id']}", headers=h).json()
    m = ev["overall_metrics"]
    for k in (1, 5, 10, 20):
        for name in ("precision", "recall", "f1", "map", "ndcg", "mrr"):
            assert 0.0 <= m[f"{name}_at_{k}"] <= 1.0
    assert "map" in m and "mrr" in m and ev["metrics_by_k"]["10"]["ndcg"] == m["ndcg_at_10"]
    assert m["recall_at_20"] > 0.5
    assert ev["evaluated_queries"] == 4 and ev["skipped_queries"] == 0 and ev["total_queries"] == 4
    assert ev["dataset_name"] == "t1-frozen" and ev["config"]["k_values"] == [1, 5, 10, 20]
    # abstention, as Mixpeek reports it: flat keys in overall_metrics. The no-answer query ran too; this retriever
    # always returns something, so it answered wrongly
    assert {k: m[k] for k in ("no_answer_queries", "abstained", "answered_wrongly", "abstention_rate")} == {
        "no_answer_queries": 1.0, "abstained": 0.0, "answered_wrongly": 1.0, "abstention_rate": 0.0}
    assert "abstention" not in ev and not any(k.startswith("pass_rate") for k in m)  # no hit metric asked for
    na = [q for q in ev["query_results"] if q.get("no_answer")]
    assert na == [{"query_id": na[0]["query_id"], "status": "evaluated", "no_answer": True, "retrieved_count": 10}]
    # with hit: pass_rate_at_k over all five queries, a hit or a correct no-match
    s = c.post(f"/v1/retrievers/{rid}/evaluations", headers=h, json={
        "dataset_name": "t1-frozen", "evaluation_config": {"k_values": [10], "metrics": ["hit", "recall"]}}).json()
    ev = c.get(f"/v1/retrievers/{rid}/evaluations/{s['evaluation_id']}", headers=h).json()
    m = ev["overall_metrics"]
    hits = [q["metrics"]["hit_at_10"] for q in ev["query_results"] if not q.get("no_answer")]
    assert m["hit_at_10"] == pytest.approx(sum(hits) / 4) and m["pass_rate_at_10"] == pytest.approx(sum(hits) / 5)
    assert all(q["metrics"] for q in ev["query_results"] if not q.get("no_answer"))
    # unjudged results are left out of the scores and queued for review
    assert ev["review_queue"] and {"query_id", "document_id", "rank"} <= set(ev["review_queue"][0])

    lst = c.get(f"/v1/retrievers/{rid}/evaluations", headers=h).json()
    assert lst["total"] == 2 and ev["evaluation_id"] in {e["evaluation_id"] for e in lst["evaluations"]}
    assert c.get(f"/v1/retrievers/{rid}/evaluations?dataset_name=other", headers=h).json()["total"] == 0
    assert c.get(f"/v1/retrievers/{rid}/evaluations/eval_nope", headers=h).status_code == 404
    assert c.post(f"/v1/retrievers/{rid}/evaluations", headers=h, json={"dataset_name": "nope"}).status_code == 404
    bad = c.post(f"/v1/retrievers/{rid}/evaluations", headers=h,
                 json={"dataset_name": "t1-frozen", "evaluation_config": {"metrics": ["vibes"]}})
    assert bad.status_code == 422 and "vibes" in bad.text


def test_evaluation_scores_match_a_hand_count(home):
    """A plain dataset, k_multiples_of_relevant, and a retriever that abstains: numbers checked by hand."""
    c, h = _notes(home)
    rid = c.get("/v1/retrievers/search", headers=h).json()["retriever_id"]
    labels = json.loads((EX / "notes.labels.json").read_text())
    labels["metadata"] = {"no_answer_queries": [{"query_id": "qx", "query_input": {"query": ""}, "judged": []}]}
    labels["queries"] = [q for q in labels["queries"] if q["relevant_documents"]]
    assert c.post("/v1/retrievers/evaluations/datasets", headers=h, json=labels).status_code == 200
    s = c.post(f"/v1/retrievers/{rid}/evaluations", headers=h, json={
        "dataset_name": "notes-v1", "evaluation_config": {"k_values": [1], "metrics": ["recall", "mrr"],
                                                          "k_multiples_of_relevant": [1]}}).json()
    ev = c.get(f"/v1/retrievers/{rid}/evaluations/{s['evaluation_id']}", headers=h).json()
    assert set(ev["overall_metrics"]) == {"recall_at_1", "mrr_at_1", "recall_at_1r", "mrr_at_1r", "mrr"}
    rows = [q for q in ev["query_results"] if not q.get("no_answer")]
    assert ev["overall_metrics"]["recall_at_1"] == pytest.approx(sum(q["metrics"]["recall_at_1"] for q in rows) / len(rows))
    assert ev["metrics_by_k"]["1r"]["recall"] == ev["overall_metrics"]["recall_at_1r"]
    # an empty no-answer query can't run: it is a skipped row, and with no no-answer query run there are no
    # abstention keys
    assert ev["skipped_queries"] == 1
    assert [q["status"] for q in ev["query_results"] if q.get("no_answer")] == ["skipped"]


def test_only_marked_or_hand_listed_no_answer_queries_are_scored(home):
    """marked False (no result judged relevant, never "nothing fits") is not run; marked True and a hand-built entry
    without the key are."""
    c, h = _notes(home)
    rid = c.get("/v1/retrievers/search", headers=h).json()["retriever_id"]
    labels = json.loads((EX / "notes.labels.json").read_text())
    labels["queries"] = [q for q in labels["queries"] if q["relevant_documents"]]
    labels["metadata"] = {"no_answer_queries": [
        {"query_id": "unmarked", "query_input": {"query": "pasta"}, "judged": ["n01"], "marked": False},
        {"query_id": "marked", "query_input": {"query": "pasta"}, "judged": [], "marked": True},
        {"query_id": "by_hand", "query_input": {"query": "pasta"}, "judged": []}]}
    assert c.post("/v1/retrievers/evaluations/datasets", headers=h, json=labels).status_code == 200
    s = c.post(f"/v1/retrievers/{rid}/evaluations", headers=h, json={"dataset_name": "notes-v1"}).json()
    ev = c.get(f"/v1/retrievers/{rid}/evaluations/{s['evaluation_id']}", headers=h).json()
    assert sorted(q["query_id"] for q in ev["query_results"] if q.get("no_answer")) == ["by_hand", "marked"]
    assert ev["overall_metrics"]["no_answer_queries"] == 2.0 and ev["skipped_queries"] == 0


def test_metric_interval_is_mixpeeks_bootstrap(home):
    """Mixpeek's own cases, then the interval in a real run and on the judge page."""
    import subprocess

    from minipeek.evaluations import metric_intervals

    small = [{"recall_at_5": float(i % 2), "flag": True} for i in range(10)]
    large = [{"recall_at_5": float(i % 2)} for i in range(400)]
    lo_s, hi_s = metric_intervals(small)["recall_at_5"]
    lo_l, hi_l = metric_intervals(large)["recall_at_5"]
    assert lo_s <= 0.5 <= hi_s and lo_l <= 0.5 <= hi_l and (hi_l - lo_l) < (hi_s - lo_s)
    assert metric_intervals(small) == metric_intervals(small) and "flag" not in metric_intervals(small)
    assert metric_intervals([{"recall_at_5": 1.0}]) == {}

    c, h = _notes(home)
    rid = c.get("/v1/retrievers/search", headers=h).json()["retriever_id"]
    labels = json.loads((EX / "notes.labels.json").read_text())
    labels["queries"] = [q for q in labels["queries"] if q["relevant_documents"]]
    assert c.post("/v1/retrievers/evaluations/datasets", headers=h, json=labels).status_code == 200
    s = c.post(f"/v1/retrievers/{rid}/evaluations", headers=h, json={"dataset_name": "notes-v1"}).json()
    ev = c.get(f"/v1/retrievers/{rid}/evaluations/{s['evaluation_id']}", headers=h).json()
    iv = ev["performance"]["metric_interval"]
    for k in ("recall_at_5", "ndcg_at_10"):
        assert iv[k][0] <= ev["overall_metrics"][k] + 1e-9 and ev["overall_metrics"][k] <= iv[k][1] + 1e-9
    esc = next(x for x in (Path(__file__).resolve().parents[1] / "minipeek" / "ui" / "judge.html").read_text()
               .splitlines() if x.startswith("const esc ="))
    js = esc + "\n" + _page_js("fmtMetric") + "\nconsole.log(fmtMetric('recall_at_5', 0.62, [0.48, 0.75]));" + \
        "console.log(fmtMetric('mrr', 0.5, undefined));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout.splitlines()
    assert out == ["recall@5 0.62 (0.48 to 0.75)", "mrr 0.50"]


def test_abstention_and_pass_rate_are_mixpeeks():
    """Mixpeek's own case: one hit and one correct abstention out of three queries."""
    from minipeek.evaluate import metric
    from minipeek.evaluations import abstention_metrics, pass_rates

    assert metric("hit", ["a", "b", "c"], ["c"], 3) == 1.0 and metric("hit", ["a", "b", "c"], ["c"], 2) == 0.0
    rows = [{"query_id": "n1", "returned": 0}]
    assert abstention_metrics(rows) == {"no_answer_queries": 1.0, "abstained": 1.0, "answered_wrongly": 0.0,
                                        "abstention_rate": 1.0}
    assert abstention_metrics([]) == {} and pass_rates([{"hit_at_5": 1.0}], []) == {}
    assert pass_rates([{"hit_at_5": 1.0}, {"hit_at_5": 0.0}], rows) == {"pass_rate_at_5": pytest.approx(2 / 3)}
    assert pass_rates([{"recall_at_5": 1.0}], rows) == {}


def test_a_reviewer_corrects_a_label_by_id(home):
    """GET, PATCH and DELETE by id, and the versions routes: an edit mints a version and keeps the old one."""
    c, h = _notes(home)
    a = c.post("/v1/annotations", headers=h, json={"document_id": "d1", "label": "relevant", "confidence": 0.5,
                                                   "payload": {"query_input": {"query": "dogs"}}}).json()
    aid = a["annotation_id"]
    assert c.get(f"/v1/annotations/{aid}", headers=h).json()["label"] == "relevant"
    p = c.patch(f"/v1/annotations/{aid}", headers=h, json={"label": "not_relevant", "metadata": {"reviewed": True}})
    assert p.status_code == 200, p.text
    p = p.json()
    assert p["version"] == 2 and p["label"] == "not_relevant" and p["revisions"][0]["prior"] == {"label": "relevant",
                                                                                              "metadata": None}
    same = c.patch(f"/v1/annotations/{aid}", headers=h, json={"label": "not_relevant"}).json()
    assert same["version"] == 2  # identical values mint no version
    c.patch(f"/v1/annotations/{aid}", headers=h, json={"target": {"span": {"start_s": 1, "end_s": 3}}})
    v = c.get(f"/v1/annotations/{aid}/versions", headers=h).json()
    assert v["annotation_id"] == aid and v["current_version"] == 3
    assert [(x["version"], x["current"], x["changed_fields"]) for x in v["versions"]] == [
        (1, False, []), (2, False, ["label", "metadata"]), (3, True, ["target"])]
    one = c.get(f"/v1/annotations/{aid}/versions/1", headers=h).json()
    assert (one["label"], one["version"], one["revisions"], one["metadata"]) == ("relevant", 1, [], None)
    three = c.get(f"/v1/annotations/{aid}/versions/3", headers=h).json()
    assert three["target_kind"] == "span" and c.get(f"/v1/annotations/{aid}/versions/2", headers=h).json()["target_kind"] == "document"
    assert c.get(f"/v1/annotations/{aid}/versions/4", headers=h).status_code == 404
    assert c.patch(f"/v1/annotations/{aid}", headers=h, json={"color": "red"}).status_code == 422
    assert c.delete(f"/v1/annotations/{aid}", headers=h).json() == {"deleted": True, "annotation_id": aid}
    for r in (c.get(f"/v1/annotations/{aid}", headers=h), c.delete(f"/v1/annotations/{aid}", headers=h),
              c.patch(f"/v1/annotations/{aid}", headers=h, json={"label": "x"})):
        assert r.status_code == 404


def _page_js(*names):
    """The named functions from judge.html's script, so a test can run the page's own body-building in node."""
    import re

    src = (Path(__file__).resolve().parents[1] / "minipeek" / "ui" / "judge.html").read_text()
    out = []
    for n in names:
        m = re.search(r"^(?:async )?function " + n + r"\(.*?^}\n", src, re.S | re.M)
        assert m, n
        out.append(m.group(0))
    return "\n".join(out)


def test_the_pages_own_bodies_round_trip(home):
    """Runs annotationsFor and importRow from judge.html in node, posts what they build, and reads it back."""
    import shutil
    import subprocess

    if not shutil.which("node"):
        pytest.skip("node is not installed")
    c, h = _notes(home)
    rid = c.get("/v1/retrievers/search", headers=h).json()["retriever_id"]
    res = c.post(f"/v1/retrievers/{rid}/execute", headers=h, json={"inputs": {"query": "a lazy dog"}}).json()
    docs = res["documents"][:2]
    js = ("const L = { rid: %s, schemas: {} };\nconst $ = id => ({ value: 't7' });\n" % json.dumps(rid)
          + _page_js("inputsFor", "annotationsFor", "importRow")
          + "\nconst taskName = () => $('tname').value;\n"
          + "const res = %s;\n" % json.dumps({"execution_id": res["execution_id"], "documents": docs})
          + "const judged = annotationsFor({ inputs: { query: 'a lazy dog' }, res, best: res.documents[0].document_id,"
            " none: false, marks: { [res.documents[0].document_id]: 'relevant', [res.documents[1].document_id]: 'partly' } });\n"
          + "const nothing = annotationsFor({ inputs: { query: 'a lazy dog' }, res, best: null, none: true,"
            " marks: { [res.documents[0].document_id]: 'not_relevant', [res.documents[1].document_id]: 'not_relevant' } });\n"
          + "const imported = [importRow({ query_input: 'pets', document_id: 'd9', label: 'relevant', author: 'kim' }),"
            " importRow({ document_id: 'd8', label: 'relevant', metadata: { reviewed: true } })];\n"
          + "console.log(JSON.stringify({ judged, nothing, imported }));\n")
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    j = out["judged"]
    assert [a["label"] for a in j] == ["relevant", "partly"]
    assert j[0]["payload"] == {"query_input": {"query": "a lazy dog"}, "best": True} and j[1]["payload"]["best"] is False
    assert j[0]["metadata"] == {"reviewed": True, "task": "t7"} and j[1]["target"] == {"rank": 2}
    assert j[0]["retriever_id"] == rid and j[0]["execution_id"] == res["execution_id"]
    n = out["nothing"][-1]
    assert n["label"] == "no_answer" and n["document_id"] == res["execution_id"] and "target" not in n
    imp = out["imported"]
    assert imp[0]["payload"] == {"query_input": {"query": "pets"}} and imp[0]["metadata"]["provenance"] == {"author": "kim"}
    assert "reviewed" not in imp[1]["metadata"] and all(a["retriever_id"] == rid for a in imp)
    r = c.post("/v1/annotations/bulk", headers=h, json={"create": j + out["nothing"] + imp}).json()
    assert r["failed_count"] == 0 and r["created_count"] == len(j) + len(out["nothing"]) + 2
    kinds = {a["label"]: a["target_kind"] for a in c.post("/v1/annotations/list", headers=h,
                                                          json={"limit": 100}).json()["results"]}
    assert kinds["no_answer"] == "execution" and kinds["partly"] == "rank"


def test_reviewed_only_and_sources_select_labels_and_provenance_names_each_pair():
    """Evaluation truth is people only; a training set reads the teachers it names; the dataset records which
    annotation and version decided each pair (Mixpeek's AnnotationSource.reviewed_only and sources)."""
    def a(aid, doc, label, author, reviewed=False, t=0, version=1):
        m = {"provenance": {"author": author}, **({"reviewed": True} if reviewed else {})}
        return _a(aid, doc, label, t=t, metadata=m, version=version)
    anns = [a("a1", "d1", "relevant", "teacher-a"), a("a2", "d2", "relevant", "teacher-b"),
            a("a3", "d2", "not_relevant", "ethan", reviewed=True, t=1, version=2),
            a("a4", "d3", "relevant", "ethan", reviewed=True, t=2)]
    sf = {"source_field": "metadata.provenance.author", "relevant_labels": ["relevant"]}
    qs, meta = queries_from_annotations(anns, _src(reviewed_only=True, **sf))
    assert [q["relevant_documents"] for q in qs] == [["d3"]] and meta["annotations_filtered_out"] == 2
    qs, meta = queries_from_annotations(anns, _src(sources=["teacher-a", "teacher-b"], **sf))
    assert [q["relevant_documents"] for q in qs] == [["d1", "d2"]]
    qs, meta = queries_from_annotations(anns, _src(**sf))
    d2 = meta["provenance"][qs[0]["query_id"]]["d2"]
    assert [(p["source"], p["label"], p["version"], p["reviewed"]) for p in d2] == [
        ("ethan", "not_relevant", 2, True), ("teacher-b", "relevant", 1, False)]


def test_hit_scores_the_ranking_as_shown_when_unjudged_results_are_excluded():
    """As Mixpeek does: a wrong, unjudged top result is what the caller saw, so hit@1 is 0 even under
    unjudged "exclude"; recall still scores the condensed ranking."""
    from minipeek.evaluations import _scores
    c = {"metrics": ["hit", "recall"]}
    m = _scores(["d1"], ["d1"], None, c, {"1": 1}, shown=["d9", "d1"])
    assert m["hit_at_1"] == 0.0 and m["recall_at_1"] == 1.0
