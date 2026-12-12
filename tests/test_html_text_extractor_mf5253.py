"""text_extractor source_type html runs as on Mixpeek (MF-5253, mixpeek-homepage-claude 12-12).

The html-to-structured-data converter applied locally completed and stored the field's VALUE, the page's path,
as the document's text, and embedded it: a silent wrong answer. minipeek now reads the page, embeds the article
body and writes html_article as Mixpeek does; without trafilatura it says so instead of embedding the path.
"""

import builtins

import pytest

PAGE = """<!doctype html><html lang="en"><head><title>Tide tables for the bay</title>
<meta name="description" content="When the tides turn in the bay."></head><body>
<nav>Home | About | Contact</nav>
<article><h1>Tide tables for the bay</h1>
<p>The spring tides in the bay rise highest two days after the full moon, and the neap tides follow a week later.</p>
<p>Harbour masters publish the tables each month so boats leave the mooring on the ebb.</p></article>
<footer>Copyright 2026</footer></body></html>"""


def _manifest():
    return """version: '1.0'
namespaces:
  - name: pages
    feature_extractors: [{name: text_extractor, version: v1}]
buckets:
  - name: html
    namespace: pages
    schema: {properties: {page: {type: string, required: true}}}
collections:
  - name: articles
    namespace: pages
    source: {type: bucket, bucket: html}
    feature_extractor: {name: text_extractor, version: v1, input_mappings: {text: page}, parameters: {source_type: html}}
"""


def _run(tmp_path):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    page = tmp_path / "tides.html"
    page.write_text(PAGE)
    c = TestClient(create_app(Store()))
    H = {"Authorization": "Bearer local", "X-Namespace": "pages"}
    assert c.post("/v1/manifest/apply", files={"manifest_file": ("m.yaml", _manifest())}).json()["success"]
    o = c.post("/v1/buckets/html/objects?auto_process=true", headers=H, json={"page": str(page)})
    assert o.status_code == 200, o.text
    docs = c.post("/v1/collections/articles/documents/list", json={}, headers=H).json()["results"]
    return page, docs


def test_html_source_type_embeds_the_article_not_the_path(home, tmp_path):
    pytest.importorskip("trafilatura")
    page, docs = _run(tmp_path)
    assert len(docs) == 1
    d = docs[0]
    assert str(page) not in (d.get("text") or "")
    assert "spring tides" in d["text"] and "Home | About" not in d["text"]
    assert d["html_article"]["title"] == "Tide tables for the bay"
    assert d["html_article"]["language"] == "en"
    assert d["html_article"]["extraction"] == "article"


def test_without_trafilatura_it_warns_and_never_embeds_the_path(home, tmp_path, monkeypatch):
    real = builtins.__import__

    def no_trafilatura(name, *a, **k):
        if name == "trafilatura":
            raise ImportError("no trafilatura")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_trafilatura)
    page, docs = _run(tmp_path)
    d = docs[0]
    assert not d.get("text")
    assert "minipeek[html]" in str(d.get("_internal"))


def test_apply_reads_a_manifest_from_a_url(home, tmp_path):
    from minipeek import cli

    m = tmp_path / "m.yaml"
    m.write_text(_manifest())
    assert cli._read_manifest(m.as_uri()) == _manifest()
    assert cli._read_manifest(str(m)) == _manifest()
