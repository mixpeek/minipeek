"""A PDF manifest runs locally as on Mixpeek (MF-5253, mixpeek-homepage-claude 12-12).

document_graph_extractor@v1 had no local implementation and image_extractor on a PDF raised
UnidentifiedImageError, so no PDF manifest (the pdf-to-images and document converters) ran in minipeek.
"""

import builtins

import pytest

TEXT = [
    ["The spring tides rise highest two days after the full moon.", "Harbour masters publish tables each month."],
    ["Neap tides follow a week later, when the sun and moon pull apart."],
]


def _pdf(path):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    for paras in TEXT:
        page = doc.new_page()
        y = 72
        for para in paras:
            page.insert_text((72, y), para, fontsize=11)
            y += 60
    doc.save(str(path))
    return path


def _client():
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    return TestClient(create_app(Store())), {"Authorization": "Bearer local", "X-Namespace": "docs"}


def _apply(c, extractor, mapping):
    man = f"""version: '1.0'
namespaces:
  - name: docs
    feature_extractors: [{{name: {extractor}, version: v1}}]
buckets:
  - name: pdfs
    namespace: docs
    schema: {{properties: {{file: {{type: pdf, required: true}}}}}}
collections:
  - name: out
    namespace: docs
    source: {{type: bucket, bucket: pdfs}}
    feature_extractor: {{name: {extractor}, version: v1, input_mappings: {{{mapping}: file}}}}
"""
    r = c.post("/v1/manifest/apply", files={"manifest_file": ("m.yaml", man)})
    assert r.status_code == 200 and r.json()["success"], r.text


def _docs(c, H, pdf):
    o = c.post("/v1/buckets/pdfs/objects?auto_process=true", headers=H,
               json={"blobs": [{"property": "file", "type": "pdf", "data": str(pdf)}]})
    assert o.status_code == 200, o.text
    return c.post("/v1/collections/out/documents/list", json={"limit": 50}, headers=H).json()["results"]


def test_document_graph_extractor_writes_one_document_per_block(home, tmp_path):
    pdf = _pdf(tmp_path / "tides.pdf")
    c, H = _client()
    _apply(c, "document_graph_extractor", "pdf")
    docs = _docs(c, H, pdf)
    by_page = sorted((d["page_number"], d["block_index"]) for d in docs)
    assert by_page == [(1, 0), (1, 1), (2, 0)], by_page
    first = next(d for d in docs if d["page_number"] == 1 and d["block_index"] == 0)
    assert "spring tides" in first["text_raw"] and first["total_pages"] == 2 and first["bbox"]
    assert all("no PDF" not in str(d.get("_internal")) for d in docs)


def test_image_extractor_over_a_pdf_writes_one_document_per_page(home, tmp_path):
    pdf = _pdf(tmp_path / "tides.pdf")
    c, H = _client()
    _apply(c, "image_extractor", "image")
    docs = _docs(c, H, pdf)
    assert sorted(d["page_number"] for d in docs) == [1, 2]
    assert all(d["total_pages"] == 2 for d in docs)


def test_without_pymupdf_blocks_come_from_poppler(home, tmp_path, monkeypatch):
    pdf = _pdf(tmp_path / "tides.pdf")
    real = builtins.__import__

    def no_fitz(name, *a, **k):
        if name == "fitz":
            raise ImportError("no fitz")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_fitz)
    from minipeek.extract import pdf_blocks

    blocks = pdf_blocks(str(pdf))
    assert {b["page_number"] for b in blocks} == {1, 2}
    assert any("Neap tides" in b["text_raw"] for b in blocks)
