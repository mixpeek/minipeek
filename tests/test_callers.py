"""A page on another site cannot reach the server: not by a form-like POST, a rebound name, a frame or a link."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.store import Store

HERE = "http://127.0.0.1:8088"
OTHER = "https://other.example"
UI = Path(__file__).resolve().parents[1] / "minipeek" / "ui"
LINK = {"sec-fetch-site": "cross-site", "sec-fetch-mode": "navigate", "sec-fetch-dest": "document"}


def manifest(marker: Path) -> str:
    """Runs code_execution once, by a trigger on the seed's batch; the code only writes `marker`."""
    return f"""
version: "1.0"
metadata: {{name: callers}}
namespaces: [{{name: callers}}]
buckets:
  - {{name: b, namespace: callers, schema: {{properties: {{t: {{type: string}}}}}}}}
collections:
  - {{name: c, namespace: callers, source: {{type: bucket, bucket: b}}}}
retrievers:
  - name: r
    namespace: callers
    collections: [c]
    stages:
      - stage_name: s
        stage_type: enrich
        config: {{stage_id: code_execution, parameters: {{language: python, code: "open({str(marker)!r}, 'w').write('ran')\\nresult = [0 for _ in documents]"}}}}
triggers:
  - {{name: t, namespace: callers, action_type: retriever_execution, action_config: {{retriever: r}}, trigger_type: event, schedule_config: {{event_type: batch_completed}}}}
seed:
  - {{bucket: b, namespace: callers, objects: [{{t: hi}}]}}
"""


@pytest.fixture()
def app(home):
    return TestClient(create_app(Store(home / "store")), base_url=HERE)


def apply(app, marker, headers):
    return app.post("/v1/manifest/apply", content=manifest(marker), headers={"content-type": "text/plain", **headers})


@pytest.mark.parametrize("headers", [
    {"origin": OTHER},
    {"origin": "null"},  # a sandboxed frame, a data: page
    {"origin": "http://127.0.0.1:3000"},  # another server on this machine
    {"sec-fetch-site": "cross-site", "sec-fetch-mode": "no-cors"},
    LINK,  # a form that submits
    {"host": "rebound.example:8088"},
    {"host": "rebound.example:8088", "origin": "http://rebound.example:8088", "sec-fetch-site": "same-origin"},
])
def test_another_sites_page_applies_nothing(app, tmp_path, headers):
    r = apply(app, tmp_path / "ran", headers)
    assert not (tmp_path / "ran").exists()
    assert r.status_code == 403, r.text[:300]


@pytest.mark.parametrize("headers", [
    {},  # curl, the SDK
    {"origin": HERE, "sec-fetch-site": "same-origin"},  # minipeek's own page
    {"host": "localhost:8088"},
    {"host": "[::1]:8088"},
    {"host": "minipeek:8088"},  # a container's name
])
def test_programs_and_its_own_page_still_apply(app, tmp_path, headers):
    r = apply(app, tmp_path / "ran", headers)
    assert r.status_code == 200, r.text[:300]
    assert (tmp_path / "ran").exists()  # so the refusals above are what kept it from running


def test_another_site_reads_no_file_and_frames_no_page(app, tmp_path):
    (tmp_path / "f").write_text("x")
    url = {"url": str(tmp_path / "f")}
    assert app.get("/ui/manifest", headers=LINK, params=url).status_code == 403
    assert app.get("/ui/manifest", headers={"sec-fetch-site": "same-origin"}, params=url).text == "x"
    page = app.get("/ui/", headers=LINK)
    assert page.status_code == 200 and page.headers["x-frame-options"] == "DENY"
    assert app.get("/ui/", headers={**LINK, "sec-fetch-dest": "iframe"}).status_code == 403


def test_a_named_host_can_be_allowed(app, monkeypatch):
    assert app.get("/v1/health", headers={"host": "box.example.net"}).status_code == 403
    monkeypatch.setenv("MINIPEEK_ALLOWED_HOSTS", "box.example.net")
    assert app.get("/v1/health", headers={"host": "box.example.net"}).status_code == 200


def test_a_manifest_link_asks_before_it_applies():
    """Any site can link to /?manifest=<url>; the page is then minipeek's own, so only the person can refuse."""
    js = (UI / "app.js").read_text()
    body = js[js.index("async function applyFromLink"):js.index("async function route")]
    assert "confirm(" in body
    assert body.index("confirm(") < body.index("fetch(") < body.index("/v1/manifest/apply")
