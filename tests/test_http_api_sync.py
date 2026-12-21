"""Storage connections of provider http_api and their bucket syncs, against a local JSON API (a stdlib http.server
fixture, never the network): the first sync makes one object per item, a re-sync takes only the items whose modified
time moved, pagination by cursor, by offset and by next-page URL, items_path nesting, schema_mapping over the item's
fields, a failing item to the dead-letter queue, and a 404 answered as a failed test and a failed job."""
import json
import os
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from minipeek import http_api
from minipeek.server import create_app
from minipeek.store import Store


def _items(n=5):
    return [{"id": f"org/model-{i}", "title": f"model {i}", "downloads": 100 - i, "tags": ["feature-extraction"],
             "lastModified": f"2024-0{i + 1}-01T00:00:00.000Z", "card": {"nested": True}} for i in range(n)]


@pytest.fixture()
def api(monkeypatch):
    monkeypatch.setattr(http_api, "RETRY_BACKOFF_S", 0)
    state = {"items": _items(), "log": [], "fail_once": set()}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            state["log"].append({"path": u.path, "q": q, "headers": dict(self.headers)})
            items = state["items"]
            if u.path in state["fail_once"]:
                state["fail_once"].discard(u.path)
                return self._send(503, {"error": "busy"})
            if u.path == "/flat":
                return self._send(200, items)
            if u.path == "/offset":
                off, lim = int(q.get("offset", 0)), int(q.get("limit", 100))
                return self._send(200, {"results": items[off: off + lim]})
            if u.path == "/cursor":
                off, lim = int(q.get("cursor", 0)), int(q.get("limit", 100))
                nxt = str(off + lim) if off + lim < len(items) else None
                return self._send(200, {"data": {"items": items[off: off + lim]}, "meta": {"next_cursor": nxt}})
            if u.path == "/link":
                page = int(q.get("page", 0))
                nxt = f"/link?page={page + 1}" if (page + 1) * 2 < len(items) else None
                return self._send(200, {"items": items[page * 2: page * 2 + 2], "links": {"next": nxt}})
            return self._send(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", state
    srv.shutdown()
    srv.server_close()


def _wait(c, path, H):
    for _ in range(400):
        j = c.get(path, headers=H).json()
        if j["status"] != "running":
            return j
        time.sleep(0.025)
    raise AssertionError("the sync job did not finish")


def _setup(tmp_path, cfg, schema=None):
    c = TestClient(create_app(Store(tmp_path / "store")))
    c.post("/v1/namespaces", json={"namespace_name": "hf"})
    H = {"X-Namespace": "hf"}
    b = c.post("/v1/buckets", headers=H, json={"bucket_name": "models", "bucket_schema": {"properties": schema or {
        "content": {"type": "text"}, "title": {"type": "string"}}}}).json()
    conn = c.post("/v1/organizations/connections", json={"name": "api", "provider_type": "http_api",
                                                         "provider_config": cfg, "test_before_save": True})
    assert conn.status_code == 200, conn.text
    return c, H, b, conn.json()


def _sync(c, H, b, conn, url, **extra):
    r = c.post(f"/v1/buckets/{b['bucket_id']}/syncs", headers=H, json={
        "connection_id": conn["connection_id"], "source_path": url, "sync_mode": "continuous", **extra})
    assert r.status_code == 200, r.text
    return f"/v1/buckets/{b['bucket_id']}/syncs/{r.json()['sync_config_id']}"


def _run(c, H, base):
    t = c.post(base + "/trigger", headers=H).json()
    assert t["status"] == "running", t
    return _wait(c, f"{base}/jobs/{t['sync_job_id']}", H)


def _objects(c, H, b):
    return c.post(f"/v1/buckets/{b['bucket_id']}/objects/list", headers=H, json={"limit": 100}).json()["results"]


def _content(o):
    blob = next(bl for bl in o["blobs"] if bl["property"] == "content")
    return json.loads(Path(blob["properties"]["value"]).read_text())


def test_first_sync_then_a_delta_takes_only_the_bumped_item(tmp_path, api):
    url, state = api
    c, H, b, conn = _setup(tmp_path, {"provider_type": "http_api", "item_id_field": "id",
                                      "item_modified_field": "lastModified",
                                      "credentials": {"type": "http_headers", "headers": {"Authorization": "Bearer t0k"}}})
    assert conn["provider_config"]["credentials"]["headers"] == {"Authorization": "********"}
    # no sync yet, so no URL: Mixpeek's answer, without a request
    cid = conn["connection_id"]
    assert c.post(f"/v1/organizations/connections/{cid}/test").json() == {
        "success": True, "message": "HTTP API provider configured", "details": {}}
    base = _sync(c, H, b, conn, url + "/flat")
    t = c.post(f"/v1/organizations/connections/{cid}/test").json()  # now a real GET of the sync's URL
    assert t["success"] and t["details"]["items"] == 5, t
    job = _run(c, H, base)
    assert (job["status"], job["total_files"], job["files_synced"], job["files_failed"]) == ("completed", 5, 5, 0), job
    objs = _objects(c, H, b)
    assert len(objs) == 5
    by_src = {o["metadata"]["source_object_id"]: o for o in objs}
    assert set(by_src) == {f"org/model-{i}" for i in range(5)}
    o0 = by_src["org/model-0"]
    assert o0["metadata"]["provider"] == "http_api" and o0["metadata"]["original_path"] == "/127.0.0.1/org/model-0.json"
    assert _content(o0)["title"] == "model 0"  # the item's JSON is the content blob
    hits = [r for r in state["log"] if r["path"] == "/flat"]
    assert hits[-1]["headers"]["Authorization"] == "Bearer t0k"
    assert hits[-1]["headers"]["User-Agent"] == "Mixpeek HTTP API Sync/1.0"

    # nothing moved: every item is older than the last run
    job = _run(c, H, base)
    assert (job["total_files"], job["files_synced"]) == (0, 0), job
    # item 2's modified time moves; item 3 changes without moving its time, so the delta does not take it
    state["items"][2]["lastModified"] = datetime.now(timezone.utc).isoformat()
    state["items"][2]["title"] = "model 2, retrained"
    state["items"][3]["title"] = "model 3, silently edited"
    job = _run(c, H, base)
    assert (job["status"], job["total_files"], job["files_synced"]) == ("completed", 1, 1), job
    objs2 = _objects(c, H, b)
    assert {o["object_id"] for o in objs2} == {o["object_id"] for o in objs}  # updated in place, no duplicates
    by2 = {o["metadata"]["source_object_id"]: o for o in objs2}
    assert _content(by2["org/model-2"])["title"] == "model 2, retrained"
    assert _content(by2["org/model-3"])["title"] == "model 3"
    m = c.get(base + "/metrics", headers=H).json()
    assert (m["sync_run_counter"], m["total_files_synced"], m["healthy"]) == (3, 6, True)
    assert "http_api_modified_since" not in c.get(base, headers=H).json()


def test_cursor_pages_into_nested_items_with_a_schema_mapping(tmp_path, api):
    url, state = api
    c, H, b, conn = _setup(tmp_path, {"items_path": "data.items", "pagination": {
        "next_path": "meta.next_cursor", "cursor_param": "cursor", "limit_param": "limit", "page_size": 2}},
        schema={"content": {"type": "text"}, "title": {"type": "string"}, "host": {"type": "string"},
                "downloads": {"type": "integer"}, "kind": {"type": "string"}})
    base = _sync(c, H, b, conn, url + "/cursor", schema_mapping={"mappings": {
        "content": {"target_type": "blob", "source": {"type": "file"}},
        "title": {"target_type": "field", "source": {"type": "metadata", "key": "http_api_title"}, "transform": "uppercase"},
        "downloads": {"target_type": "field", "source": {"type": "metadata", "key": "http_api_downloads"}},
        "host": {"target_type": "field", "source": {"type": "folder_path", "segment": 0}},
        "kind": {"target_type": "field", "source": {"type": "constant", "value": "model"}}}})
    job = _run(c, H, base)
    assert (job["status"], job["files_synced"]) == ("completed", 5), job
    pages = [r["q"] for r in state["log"] if r["path"] == "/cursor"]
    assert pages == [{"limit": "2"}, {"limit": "2", "cursor": "2"}, {"limit": "2", "cursor": "4"}]
    objs = sorted(_objects(c, H, b), key=lambda o: o["title"])
    assert [o["title"] for o in objs] == [f"MODEL {i}" for i in range(5)]
    assert {o["host"] for o in objs} == {"127.0.0.1"} and {o["kind"] for o in objs} == {"model"}
    assert objs[0]["downloads"] == 100
    # a required field the item lacks sends that item to the dead-letter queue, keyed by its id
    c.patch(base, headers=H, json={"schema_mapping": {"mappings": {
        "content": {"target_type": "blob", "source": {"type": "file"}},
        "title": {"target_type": "field", "source": {"type": "metadata", "key": "http_api_missing"}, "required": True}}}})
    state["items"].append({"id": "org/new", "title": "new"})
    job = _run(c, H, base)
    assert (job["files_synced"], job["files_failed"]) == (0, 1), job
    dl = c.post(base + "/dlq", headers=H, json={}).json()
    assert dl["total"] == 1 and dl["results"][0]["file_path"] == "org/new"
    assert c.post(base + "/dlq/requeue", headers=H, json={}).json() == {"requeued": 1}


def test_offset_pages_until_a_short_page_and_honours_max_pages(tmp_path, api):
    url, state = api
    c, H, b, conn = _setup(tmp_path, {"items_path": "results", "pagination": {
        "offset_param": "offset", "limit_param": "limit", "page_size": 2}})
    base = _sync(c, H, b, conn, url + "/offset")
    assert _run(c, H, base)["files_synced"] == 5
    assert [r["q"]["offset"] for r in state["log"] if r["path"] == "/offset"] == ["0", "2", "4"]
    # a second sync on the same connection, capped at two pages
    c.patch(f"/v1/organizations/connections/{conn['connection_id']}", json={"provider_config": {
        "items_path": "results", "pagination": {"offset_param": "offset", "limit_param": "limit", "page_size": 2,
                                                "max_pages": 2}}})
    b2 = c.post("/v1/buckets", headers=H, json={"bucket_name": "capped", "bucket_schema": {"properties": {
        "content": {"type": "text"}}}}).json()
    base2 = _sync(c, H, b2, conn, url + "/offset")
    assert _run(c, H, base2)["files_synced"] == 4


def test_a_next_page_url_is_followed_and_a_503_retried(tmp_path, api):
    url, state = api
    state["fail_once"].add("/link")
    c, H, b, conn = _setup(tmp_path, {"items_path": "items", "pagination": {"next_path": "links.next"}})
    base = _sync(c, H, b, conn, url + "/link")
    job = _run(c, H, base)
    assert (job["status"], job["files_synced"]) == ("completed", 5), job
    assert [r["q"].get("page") for r in state["log"] if r["path"] == "/link"] == [None, None, "1", "2"]


def test_a_404_is_a_failed_test_and_a_failed_job(tmp_path, api):
    url, _ = api
    c, H, b, conn = _setup(tmp_path, {})
    cid = conn["connection_id"]
    assert conn["capabilities"] == {"bucket_sync": ["trigger"], "live_read": None}
    base = _sync(c, H, b, conn, url + "/missing")
    t = c.post(f"/v1/organizations/connections/{cid}/test")
    assert t.status_code == 200 and t.json()["success"] is False and t.json()["details"]["status"] == 404, t.text
    job = _run(c, H, base)
    assert job["status"] == "failed" and "404" in job["error"], job
    m = c.get(base + "/metrics", headers=H).json()
    assert m["consecutive_failures"] == 1 and m["healthy"] is False and "404" in m["last_error"]
    # a config outside HTTPAPIConfig is refused, naming the field; so is a sync with no URL
    r = c.post("/v1/organizations/connections", json={"name": "bad", "provider_type": "http_api",
                                                      "provider_config": {"http_method": "PUT", "request_timeout": 1}})
    assert r.status_code == 422 and "http_method" in r.text and "request_timeout" in r.text
    r = c.post(f"/v1/buckets/{b['bucket_id']}/syncs", headers=H, json={"connection_id": cid, "source_path": "models/"})
    assert r.status_code == 422 and "source_path" in r.text
    spec = os.environ.get("MIXPEEK_REPO")
    if spec:
        import importlib.util

        sp = importlib.util.spec_from_file_location("route_shapes", Path(__file__).parent / "test_route_shapes.py")
        rs = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(rs)
        oa = json.loads((Path(spec) / "server" / "openapi.json").read_text())
        rs.check(oa, "POST", f"/v1/organizations/connections/{cid}/test", t)
        rs.check(oa, "GET", f"/v1/organizations/connections/{cid}", c.get(f"/v1/organizations/connections/{cid}"))
        rs.check(oa, "GET", base + "/metrics", c.get(base + "/metrics", headers=H))
        rs.check(oa, "POST", base + "/jobs", c.post(base + "/jobs", headers=H, json={}))
