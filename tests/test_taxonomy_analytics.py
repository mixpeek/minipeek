"""Cloud's taxonomy step analytics (transitions, paths, available steps, run history) over hand-labelled threads."""
import statistics
from datetime import datetime, timedelta, timezone

import pytest

from minipeek import taxonomy_analytics as ta
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: ta}]
buckets: [{name: mail, namespace: ta, schema: {properties: {text: {type: string}}}}]
collections:
- {name: emails, namespace: ta, source: {type: bucket, bucket: mail}, feature_extractor: {feature_extractor_name: text_extractor, version: v1, input_mappings: {text: text}}}
"""

DAY = 86400
T0 = datetime(2026, 1, 5, tzinfo=timezone.utc)

# thread -> (sender domain, [(step, days after T0)])
THREADS = {
    "t1": ("a.com", [("inquiry", 0), ("closed_won", 1)]),
    "t2": ("a.com", [("inquiry", 0), ("followup", 1), ("closed_won", 3)]),
    "t3": ("b.com", [("inquiry", 0), ("closed_won", 5)]),
    "t4": ("b.com", [("inquiry", 0)]),
    "t5": ("b.com", [("followup", 2)]),
    "t6": ("b.com", [("inquiry", 0), ("closed_won", 40)]),
}


@pytest.fixture()
def setup(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("ta")
    tax = ns.put("taxonomies", {
        "taxonomy_name": "stages", "labels": [{"label": "inquiry"}, {"label": "followup"}, {"label": "closed_won"}],
        "target_field": "stage", "match_on": "mixpeek://text_extractor@v1",
        "config": {"step_analytics": {
            "timestamp_field": "sent_at", "sequence_id_field": "thread_id",
            "covariates": [{"field_path": "domain", "covariate_type": "categorical", "name": "Domain"}]}}})
    coll = ns.find("collections", "emails")
    rows = []
    for thread, (domain, steps) in THREADS.items():
        for i, (step, days) in enumerate(steps):
            # what service.apply_taxonomy leaves on an inline-label document: the label at the target field and
            # the assignment under enrichments.taxonomies
            rows.append({"document_id": f"{thread}_{i}", "thread_id": thread, "domain": domain,
                         "sent_at": (T0 + timedelta(days=days)).isoformat(), "stage": step,
                         "enrichments": {"taxonomies": [{"taxonomy_id": tax["taxonomy_id"], "label": step,
                                                         "score": 0.9}]}})
    ns.write_rows("collections", coll["collection_id"], rows)
    return svc, ns, tax["taxonomy_id"], coll["collection_id"]


def test_transitions_counts_rate_durations_predictors(setup):
    svc, ns, tid, cid = setup
    body = {"collection_id": cid, "taxonomy_id": tid, "from_step": "inquiry", "to_step": "closed_won",
            "min_support": 2}
    r = ta.transitions(svc, ns, tid, body)
    # t1, t2, t3, t4, t6 start at inquiry; t4 never closes
    assert (r["count"], r["converted"], r["conversion_rate"]) == (5, 4, 0.8)
    durs = [1 * DAY, 3 * DAY, 5 * DAY, 40 * DAY]
    d = r["durations_sec"]
    assert d["mean"] == 1058400.0 and d["median"] == d["p50"] == 345600.0
    assert d["p90"] == pytest.approx(2548800.0) and d["p95"] == pytest.approx(3002400.0)
    assert d["min"] == 86400.0 and d["max"] == 3456000.0
    assert d["std_dev"] == pytest.approx(statistics.stdev(durs))
    # Domain from the inquiry event: a.com 2/2 (lift 1.25), b.com 2/3 (lift 0.833); sorted by |lift - 1|
    assert [(p["value"], p["count"]) for p in r["top_predictors"]] == [("a.com", 2), ("b.com", 3)]
    assert r["top_predictors"][0]["lift"] == pytest.approx(1.25)
    assert r["top_predictors"][1]["conversion_rate"] == pytest.approx(2 / 3)
    assert r["top_predictors"][1]["lift"] == pytest.approx((2 / 3) / 0.8)
    assert r["metadata"] == {"collection_id": cid, "taxonomy_id": tid, "max_window_days": None,
                             "total_events_analyzed": 11, "total_sequences": 6}

    # a 30-day window drops t6's 40-day close
    w = ta.transitions(svc, ns, tid, {**body, "max_window_days": 30})
    assert (w["count"], w["converted"], w["conversion_rate"]) == (5, 3, 0.6)
    assert w["durations_sec"]["max"] == 5 * DAY

    # a metadata filter narrows the events to one thread
    f = ta.transitions(svc, ns, tid, {**body, "min_support": 1, "filters": {"metadata.thread_id": "t2"}})
    assert (f["count"], f["converted"], f["durations_sec"]["mean"]) == (1, 1, 3 * DAY)


def test_paths(setup):
    svc, ns, tid, cid = setup
    r = ta.paths(svc, ns, tid, {"collection_id": cid, "taxonomy_id": tid, "from_step": "inquiry",
                                "to_step": "closed_won", "min_support": 1})
    assert (r["total_sequences"], r["completed_sequences"], r["completion_rate"]) == (5, 4, 0.8)
    assert r["paths"] == [
        {"path": ["inquiry", "closed_won"], "count": 3, "percentage": 75.0,
         "avg_duration_sec": (1 + 5 + 40) * DAY / 3},
        {"path": ["inquiry", "followup", "closed_won"], "count": 1, "percentage": 25.0,
         "avg_duration_sec": 3.0 * DAY},
    ]


def test_available_steps(setup):
    svc, ns, tid, cid = setup
    r = ta.available_steps(svc, ns, tid, {"collection_id": cid})
    assert (r["total_events"], r["total_sequences"]) == (11, 11)
    assert [(s["step_key"], s["event_count"]) for s in r["steps"]] == [("inquiry", 5), ("closed_won", 4),
                                                                      ("followup", 2)]
    assert r["steps"][0]["first_seen"] == "2026-01-05 00:00:00.000"
    assert ta.available_steps(svc, ns, "tax_nope", {"collection_id": cid})["steps"] == []


def test_refusals(setup):
    svc, ns, tid, cid = setup
    body = {"collection_id": cid, "taxonomy_id": tid, "from_step": "inquiry", "to_step": "closed_won",
            "min_support": 6}
    with pytest.raises(ta.AnalyticsError) as e:
        ta.transitions(svc, ns, tid, body)
    assert e.value.status == 422
    assert e.value.message == "Insufficient data: only 5 sequences with 'inquiry' (minimum 6 required)"
    with pytest.raises(ta.AnalyticsError) as e:
        ta.transitions(svc, ns, "tax_missing", {**body, "taxonomy_id": "tax_missing"})
    assert (e.value.status, e.value.message) == (404, "Taxonomy tax_missing not found")
    with pytest.raises(ta.AnalyticsError) as e:
        ta.transitions(svc, ns, tid, {**body, "max_window_days": 400})
    assert e.value.status == 422
    with pytest.raises(ta.AnalyticsError) as e:
        ta.get_run(svc, ns, tid, "taxrun_nope")
    assert (e.value.status, e.value.message) == (404, f"Analytics run 'taxrun_nope' not found for taxonomy '{tid}'")


def test_runs_saved_listed_rerun(setup):
    svc, ns, tid, cid = setup
    body = {"collection_id": cid, "taxonomy_id": tid, "from_step": "inquiry", "to_step": "closed_won",
            "min_support": 2}
    ta.transitions(svc, ns, tid, body)
    ta.transitions(svc, ns, tid, body)  # same params: the same run, run_count 2
    ta.paths(svc, ns, tid, {**body, "min_support": 1})
    assert len(ns.table.rows("taxonomy_run:")) == 2  # rows of the namespace's state table, no file
    listed = ta.list_runs(svc, ns, tid, {})
    assert (listed["total"], listed["page"], listed["page_size"]) == (2, 1, 20)
    assert [r["analysis_type"] for r in listed["runs"]] == ["paths", "transitions"]  # newest first
    tr = ta.list_runs(svc, ns, tid, {"analysis_type": "transitions"})["runs"]
    assert len(tr) == 1 and tr[0]["run_count"] == 2 and tr[0]["run_id"].startswith("taxrun_")
    assert tr[0]["params"] == {"collection_id": cid, "taxonomy_id": tid, "from_step": "inquiry",
                               "to_step": "closed_won", "min_support": 2}
    assert tr[0]["result"]["converted"] == 4
    got = ta.get_run(svc, ns, tid, tr[0]["run_id"])
    assert got["params_hash"] == tr[0]["params_hash"]
    again = ta.rerun(svc, ns, tid, tr[0]["run_id"])
    assert again["count"] == 5 and ta.get_run(svc, ns, tid, tr[0]["run_id"])["run_count"] == 3
    assert ta.list_runs(svc, ns, "tax_other", {})["total"] == 0


def test_routes_answer(home):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.service import Service

    c = TestClient(create_app(Service().store))
    assert c.post("/v1/taxonomies/tax_nope/analytics/transitions", headers={"X-Namespace": "x"},
                  json={"collection_id": "c", "taxonomy_id": "tax_nope", "from_step": "a", "to_step": "b"}).status_code in (404, 422)
