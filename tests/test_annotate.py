"""The annotate page and command: a person's labels go through Mixpeek's annotation calls and come out as an answer
key (truth: person) that measure accepts."""
import json

import pytest
import yaml


def _client():
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    return TestClient(create_app(Store()))


@pytest.fixture()
def task(home, tmp_path, monkeypatch):
    media = tmp_path / "clips"
    media.mkdir()
    for n in ("a", "b", "c"):
        (media / f"{n}.mp4").write_bytes(b"not really a video")
    (media / "d.txt").write_text("hello there")
    t = {"dataset": "scenes", "version": 1, "by": "reviewer-1", "key": "scenes.key.yaml", "namespace": "labels-ns",
         "labels": ["intro", "outro"], "values": {"beats": "number", "mood": ["calm", "tense"]}, "transcribe": True,
         "media": ["clips/a.mp4", "clips/b.mp4", "clips/c.mp4", "clips/d.txt"]}
    f = tmp_path / "task.yaml"
    f.write_text(yaml.safe_dump(t))
    monkeypatch.setenv("MINIPEEK_ANNOTATE_TASK", str(f))
    monkeypatch.delenv("MINIPEEK_JUDGE_TASKS", raising=False)
    return f


def _save(c, oid, payload, by="reviewer-1"):
    h = {"X-Namespace": "labels-ns"}
    body = {"document_id": oid, "label": "labelled", "actor_id": by, "actor_type": "user",
            "metadata": {"task": "scenes", "kind": "annotate"}, "payload": payload}
    r = c.post("/v1/annotations", headers=h, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _export(task, out):
    from minipeek.cli import main

    return main(["annotate", str(task), "--export", str(out)])


def test_page_task_and_media(task):
    c = _client()
    assert c.get("/", follow_redirects=False).headers["location"] == "/ui/annotate"
    page = c.get("/ui/annotate")
    assert page.status_code == 200 and "/ui/static/annotate.js" in page.text and "Mark start" in page.text
    assert c.get("/ui/static/annotate.js").status_code == 200
    t = c.get("/ui/annotate/task").json()
    assert t["labels"] == ["intro", "outro"] and t["by"] == "reviewer-1"
    assert [(o["id"], o["kind"]) for o in t["objects"]] == [("a", "video"), ("b", "video"), ("c", "video"), ("d", "text")]
    assert t["objects"][3]["text"] == "hello there"
    assert c.get(t["objects"][0]["url"]).content == b"not really a video"
    assert c.get("/ui/annotate/media?id=../task").status_code == 404  # only what the task names
    # the page's routes are the UI's own: none is in the API schema
    assert not [p for p in c.get("/openapi.json").json()["paths"] if "annotate" in p]


def test_no_task_says_how(home, monkeypatch):
    monkeypatch.delenv("MINIPEEK_ANNOTATE_TASK", raising=False)
    r = _client().get("/ui/annotate/task")
    assert r.status_code == 404 and "minipeek annotate" in r.text


def test_labels_round_trip_and_export(task, tmp_path):
    c = _client()
    c.get("/ui/annotate/task")  # makes the task's namespace
    a = _save(c, "a", {"spans": [{"start": 0, "end": 2.5, "label": "intro"}], "values": {"beats": 3}, "length": 10})
    # an edit is a PATCH, which keeps the earlier version
    r = c.patch(f"/v1/annotations/{a['annotation_id']}", headers={"X-Namespace": "labels-ns"}, json={"payload": {
        "spans": [{"start": 0, "end": 2.5, "label": "intro"}, {"start": 8, "end": 10, "label": "outro"}],
        "values": {"beats": 4, "mood": "calm"}, "text": "hi", "length": 10}})
    assert r.status_code == 200 and r.json()["version"] == 2
    _save(c, "b", {"spans": [], "values": {}})  # nothing here: still labelled
    _save(c, "c", {"spans": [{"start": 1, "end": 2, "label": "intro"}]}, by="someone-else")  # not this labeller's
    got = c.post("/v1/annotations/list", headers={"X-Namespace": "labels-ns"}, json={"label": "labelled"}).json()
    assert {x["document_id"] for x in got["results"]} == {"a", "b", "c"}

    out = tmp_path / "scenes.key.yaml"
    assert _export(task, out) == 0
    from minipeek import measure

    key = measure.load_key(out)
    assert key["truth"] == "person" and key["labelled_by"] == "reviewer-1" and key["dataset"] == "scenes"
    assert set(key["objects"]) == {"a", "b"}
    assert key["objects"]["a"] == {"length": 10, "spans": [{"start": 0, "end": 2.5, "label": "intro"},
                                                          {"start": 8, "end": 10, "label": "outro"}],
                                   "values": {"beats": 4, "mood": "calm"}, "text": "hi"}
    side = json.loads((tmp_path / "scenes.key.yaml.sources.json").read_text())
    assert side["unlabelled"] == ["c", "d"] and side["media"]["a"].endswith("a.mp4")
    # the key scores: a perfect prediction gets 1
    pred = {k: {"spans": v.get("spans", []), "values": v.get("values", {}), "text": v.get("text", "")} for k, v in key["objects"].items()}
    assert measure.score(key, pred)["measures"]["span_f1"] == 1.0

    # an existing key is never rewritten
    before = out.read_text()
    with pytest.raises(SystemExit):
        _export(task, out)
    assert out.read_text() == before


def test_invalid_spans_are_refused_by_name(task, tmp_path):
    c = _client()
    c.get("/ui/annotate/task")
    _save(c, "a", {"spans": [{"start": 0, "end": 5, "label": "intro"}, {"start": 4, "end": 6, "label": "outro"}]})
    _save(c, "b", {"spans": [{"start": 3, "end": 1, "label": "intro"}]})
    from minipeek import annotate
    from minipeek.service import Service
    from minipeek.store import Store

    with pytest.raises(annotate.AnnotateError) as e:
        annotate.key(Service(Store()), annotate.load_task(task))
    assert "a: spans 0-5 and 4-6 overlap" in str(e.value) and "b: span 3-1" in str(e.value)
    out = tmp_path / "bad.key.yaml"
    with pytest.raises(SystemExit):
        _export(task, out)
    assert not out.exists()


def test_named_heldout_ids(task, tmp_path):
    t = yaml.safe_load(task.read_text())
    t["heldout_ids"] = ["b"]
    task.write_text(yaml.safe_dump(t))
    c = _client()
    c.get("/ui/annotate/task")
    _save(c, "a", {"spans": [{"start": 0, "end": 1, "label": "intro"}]})
    _save(c, "b", {"spans": [{"start": 0, "end": 1, "label": "outro"}]})
    out = tmp_path / "k.yaml"
    assert _export(task, out) == 0
    assert yaml.safe_load(out.read_text())["heldout_ids"] == ["b"]


def test_a_bucket_is_a_source_too(home, monkeypatch, tmp_path):
    monkeypatch.delenv("MINIPEEK_ANNOTATE_TASK", raising=False)
    clip = tmp_path / "x.mp4"
    clip.write_bytes(b"clip")
    c = _client()
    assert c.post("/v1/namespaces", json={"namespace_name": "media-ns"}).status_code in (200, 201)
    h = {"X-Namespace": "media-ns"}
    assert c.post("/v1/buckets", headers=h, json={"bucket_name": "clips", "bucket_schema": {
        "properties": {"video": {"type": "video"}}}}).status_code in (200, 201)
    r = c.post("/v1/buckets/clips/objects", headers=h, json={"blobs": [{"property": "video", "type": "video", "data": str(clip)}]})
    assert r.status_code in (200, 201), r.text
    t = c.get("/ui/annotate/task?ns=media-ns&bucket=clips&labels=intro,outro&values=beats:number").json()
    assert t["labels"] == ["intro", "outro"] and t["values"] == {"beats": "number"}
    [o] = t["objects"]
    assert o["kind"] == "video" and c.get(o["url"]).content == b"clip"
