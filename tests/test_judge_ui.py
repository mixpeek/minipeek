"""The judge page: tasks come from MINIPEEK_JUDGE_TASKS, verdicts go through Mixpeek's annotations calls."""
import json


def _client():
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    return TestClient(create_app(Store()))


def test_no_tasks_file_is_a_404_that_says_how(home, monkeypatch):
    monkeypatch.delenv("MINIPEEK_JUDGE_TASKS", raising=False)
    c = _client()
    r = c.get("/ui/judge/tasks")
    assert r.status_code == 404 and "MINIPEEK_JUDGE_TASKS" in r.text
    assert c.get("/", follow_redirects=False).headers["location"] == "/ui/"


def test_tasks_page_and_a_saved_verdict_round_trip(home, monkeypatch, tmp_path):
    tasks = {"namespace": "judge-ns", "instructions": "pick", "tasks": [
        {"id": "a1", "title": "Article", "text": "body", "candidates": [{"id": "v1", "title": "Video", "text": ""}]}]}
    f = tmp_path / "tasks.json"
    f.write_text(json.dumps(tasks))
    monkeypatch.setenv("MINIPEEK_JUDGE_TASKS", str(f))
    c = _client()
    assert c.get("/", follow_redirects=False).headers["location"] == "/ui/judge"
    assert c.get("/ui/judge").status_code == 200
    assert c.get("/ui/judge/tasks").json() == tasks
    assert c.post("/v1/namespaces", json={"namespace_name": "judge-ns"}).status_code in (200, 201)
    h = {"X-Namespace": "judge-ns"}
    # what the page's Save sends for "none fit"
    r = c.post("/v1/annotations/bulk", headers=h, json={"annotations": [
        {"document_id": "v1", "label": "not_relevant", "actor_id": "owner", "metadata": {"task_id": "a1", "kind": "candidate"}},
        {"document_id": "a1", "label": "none_fits", "actor_id": "owner", "metadata": {"task_id": "a1", "kind": "task"}}]})
    assert r.status_code == 200, r.text
    got = c.post("/v1/annotations/list", headers=h, json={"limit": 100000}).json()["results"]
    assert {(a["target_document_id"], a["label"]) for a in got} == {("v1", "not_relevant"), ("a1", "none_fits")}
