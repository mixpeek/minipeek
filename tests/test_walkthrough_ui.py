"""The Walkthrough view: steps come from MINIPEEK_WALKTHROUGH, each checked against the namespace it is about."""
import json

from conftest import EXAMPLES

UI = EXAMPLES.parent / "minipeek" / "ui"


def _client():
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    return TestClient(create_app(Store()))


def _apply_talks(c):
    r = c.post("/v1/manifest/apply", content=(EXAMPLES / "talks.manifest.yaml").read_text(),
               headers={"content-type": "application/x-yaml"})
    assert r.status_code == 200 and r.json()["success"], r.text


def test_no_file_is_no_steps_and_a_hidden_link(home, monkeypatch):
    monkeypatch.delenv("MINIPEEK_WALKTHROUGH", raising=False)
    c = _client()
    assert c.get("/ui/walkthrough/steps").json() == {"steps": []}
    page = c.get("/ui/").text
    assert '<a href="#/walkthrough" data-view="walkthrough" hidden>' in page and 'id="walkthrough"' in page
    assert "/ui/walkthrough/steps" in (UI / "app.js").read_text()


def test_the_example_walkthrough_matches_its_manifest(home, monkeypatch):
    monkeypatch.setenv("MINIPEEK_WALKTHROUGH", str(EXAMPLES / "talks.walkthrough.yaml"))
    c = _client()
    before = c.get("/ui/walkthrough/steps")  # the manifest is not applied yet: said once, and still a 200
    assert before.status_code == 200 and "no namespace 'talks'" in before.json()["error"]
    _apply_talks(c)
    w = c.get("/ui/walkthrough/steps").json()
    assert w["namespace"] == "talks" and w["title"] and "error" not in w
    assert [s["view"] for s in w["steps"]] == ["browse", "run", "taxonomy", "graph"]
    assert all(s["errors"] == [] and s["title"] and s["says"] for s in w["steps"])
    # what each step's view then asks the API for is there
    h = {"X-Namespace": "talks"}
    browse, run, tax = w["steps"][:3]
    f = {"AND": [{"field": browse["filter"]["field"], "operator": "eq", "value": browse["filter"]["value"]}]}
    docs = c.post(f"/v1/collections/{browse['collection']}/documents/list", headers=h, json={"limit": 200, "filters": f})
    assert len(docs.json()["results"]) == 3 and all(d["topic"] for d in docs.json()["results"])
    for name in (run["retriever"], run["also_run"]):
        out = c.post(f"/v1/retrievers/{name}/execute", headers=h, json={"inputs": run["inputs"]}).json()
        assert out["documents"] and out["stage_statistics"]["stages"]
    cfg = c.get(f"/v1/taxonomies/{tax['taxonomy']}", headers=h).json()["config"]
    assert cfg["retriever_id"] and cfg["source_collection"]["enrichment_fields"][0]["target_field"] == "topic"


def test_a_missing_name_is_an_error_on_its_step_not_a_500(home, monkeypatch, tmp_path):
    f = tmp_path / "walk.json"  # JSON reads as well as YAML
    f.write_text(json.dumps({"namespace": "talks", "title": "t", "steps": [
        {"title": "ok", "view": "browse", "collection": "segments"},
        {"title": "no collection", "view": "browse", "collection": "nope"},
        {"title": "no retriever", "view": "run", "retriever": "nope", "also_run": "segments_by_text"},
        {"title": "no second retriever", "view": "run", "retriever": "talks_by_text", "also_run": "nope"},
        {"title": "no taxonomy", "view": "taxonomy", "taxonomy": "nope"},
        {"title": "no name", "view": "run"},
        {"title": "no such view", "view": "chart"}]}))
    monkeypatch.setenv("MINIPEEK_WALKTHROUGH", str(f))
    c = _client()
    _apply_talks(c)
    r = c.get("/ui/walkthrough/steps")
    assert r.status_code == 200
    assert [s["errors"] for s in r.json()["steps"]] == [
        [], ["no collection named 'nope' in talks"], ["no retriever named 'nope' in talks"],
        ["no retriever named 'nope' in talks"], ["no taxonomy named 'nope' in talks"], ["a run step needs `retriever`"],
        ["view 'chart' is not one of browse, run, taxonomy, graph"]]


def test_a_file_that_cannot_be_read_says_so(home, monkeypatch, tmp_path):
    c = _client()
    monkeypatch.setenv("MINIPEEK_WALKTHROUGH", str(tmp_path / "missing.yaml"))
    r = c.get("/ui/walkthrough/steps")
    assert r.status_code == 200 and r.json()["steps"] == [] and "could not read" in r.json()["error"]
    (tmp_path / "list.yaml").write_text("- just\n- a list\n")
    monkeypatch.setenv("MINIPEEK_WALKTHROUGH", str(tmp_path / "list.yaml"))
    assert "not a mapping" in c.get("/ui/walkthrough/steps").json()["error"]
