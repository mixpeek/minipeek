"""return_presigned_urls: a local file a document names comes back as a link to this server that serves it, as Mixpeek
returns a signed URL, on a document read, a document list, a batch get and a retriever execute. /ui/media is no
longer the only way to load a document's media."""
from urllib.parse import urlsplit

H = {"Authorization": "Bearer local"}


def _setup(tmp_path):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    st = Store()
    c = TestClient(create_app(st))
    assert c.post("/v1/namespaces", json={"namespace_name": "photos"}, headers=H).status_code in (200, 201)
    n = st.namespace("photos")
    n.put("collections", {"collection_id": "col_p", "collection_name": "pics"})
    thumb = tmp_path / "beach.jpg"
    thumb.write_bytes(b"\xff\xd8beach")
    n.write_rows("collections", "col_p", [{"document_id": "d1", "kind": "photo", "thumbnail_url": str(thumb)}])
    from minipeek.service import Service

    Service(st).create_retriever(n, {"retriever_name": "photos-only", "collection_ids": ["col_p"],
                                    "stages": [{"stage_id": "attribute_filter", "stage_name": "f",
                                                "parameters": {"field": "kind", "operator": "eq", "value": "photo"}}]})
    return c, n, str(thumb)


def _served(c, url: str) -> bytes:
    """GET a returned link (on the test server) with no key and no namespace header, as a browser's <img> does."""
    parts = urlsplit(url)
    assert parts.path.startswith("/minipeek/media/"), url
    r = c.get(f"{parts.path}?{parts.query}")
    assert r.status_code == 200, r.text
    return r.content


def test_a_document_read_returns_a_link_that_serves_the_file(home, tmp_path):
    c, n, path = _setup(tmp_path)
    hdr = {**H, "X-Namespace": "photos"}
    raw = c.get("/v1/collections/col_p/documents/d1", headers=hdr).json()
    assert raw["thumbnail_url"] == path  # off by default, as on Mixpeek
    doc = c.get("/v1/collections/col_p/documents/d1", params={"return_presigned_urls": "true"}, headers=hdr).json()
    assert doc["thumbnail_url"].startswith("http") and n.id in doc["thumbnail_url"]
    assert _served(c, doc["thumbnail_url"]) == b"\xff\xd8beach"
    page = c.post("/v1/collections/col_p/documents/list", json={"return_presigned_urls": True}, headers=hdr).json()
    assert _served(c, page["results"][0]["thumbnail_url"]) == b"\xff\xd8beach"


def test_a_retriever_execute_returns_links(home, tmp_path):
    c, _, path = _setup(tmp_path)
    hdr = {**H, "X-Namespace": "photos"}
    plain = c.post("/v1/retrievers/photos-only/execute", json={"inputs": {}}, headers=hdr).json()
    assert plain["documents"][0]["thumbnail_url"] == path
    for kw in ({"json": {"inputs": {}, "return_presigned_urls": True}},
               {"json": {"inputs": {}}, "params": {"return_presigned_urls": "true"}}):
        out = c.post("/v1/retrievers/photos-only/execute", headers=hdr, **kw)
        assert out.status_code == 200, out.text
        assert _served(c, out.json()["documents"][0]["thumbnail_url"]) == b"\xff\xd8beach"


def test_batch_get_signs_by_default_as_mixpeek_does(home, tmp_path):
    c, _, path = _setup(tmp_path)
    hdr = {**H, "X-Namespace": "photos"}
    got = c.post("/v1/documents/batch-get", json={"document_ids": ["d1"]}, headers=hdr).json()
    assert _served(c, got["documents"][0]["thumbnail_url"]) == b"\xff\xd8beach"
    raw = c.post("/v1/documents/batch-get", json={"document_ids": ["d1"], "return_presigned_urls": False},
                 headers=hdr).json()
    assert raw["documents"][0]["thumbnail_url"] == path


def test_the_media_route_serves_only_what_the_namespace_names(home, tmp_path):
    c, n, path = _setup(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("no")
    from minipeek import links

    assert c.get(links.media_path(n.id), params={"ref": str(secret)}).status_code == 404
    assert c.get(links.media_path(n.id), params={"ref": path}).status_code == 200
    assert c.post("/v1/namespaces", json={"namespace_name": "other"}, headers=H).status_code in (200, 201)
    other = c.get("/v1/namespaces/other", headers=H).json()["namespace_id"]
    assert c.get(links.media_path(other), params={"ref": path}).status_code == 404


# export-google-ha57 (amux Photos), 2026-12-26: 13e5e31 turned image_url into a link under return_presigned_urls. The
# app passed the old value (a path) to /ui/media?ref= and served phones through a proxy, so it was held on a2ede68.
def test_a_link_keeps_the_stored_path_beside_it(home, tmp_path):
    c, _, path = _setup(tmp_path)
    hdr = {**H, "X-Namespace": "photos"}
    doc = c.get("/v1/collections/col_p/documents/d1", params={"return_presigned_urls": "true"}, headers=hdr).json()
    assert doc["thumbnail_url_ref"] == path
    plain = c.get("/v1/collections/col_p/documents/d1", headers=hdr).json()
    assert "thumbnail_url_ref" not in plain  # unsigned answers are unchanged


def test_links_start_with_the_public_address_when_it_is_set(home, tmp_path, monkeypatch):
    c, _, _ = _setup(tmp_path)
    monkeypatch.setenv("MINIPEEK_PUBLIC_URL", "https://photos.example.test/mp")
    hdr = {**H, "X-Namespace": "photos"}
    doc = c.get("/v1/collections/col_p/documents/d1", params={"return_presigned_urls": "true"}, headers=hdr).json()
    assert doc["thumbnail_url"].startswith("https://photos.example.test/mp/minipeek/media/")
