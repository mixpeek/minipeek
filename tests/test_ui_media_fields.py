"""/ui/media serves every media field an extractor writes on a document, and nothing a document does not name."""
import pytest

FIELDS = ["thumbnail_url", "audio_url", "face_crop_url", "video_url", "image_url", "video_segment_url", "source_video_url"]


def _setup(tmp_path):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    st = Store()
    c = TestClient(create_app(st))
    assert c.post("/v1/namespaces", json={"namespace_name": "photos"}).status_code in (200, 201)
    n = st.namespace("photos")
    n.put("collections", {"collection_id": "col_v", "collection_name": "frames"})
    doc = {"document_id": "d1"}
    for f in FIELDS:
        p = tmp_path / f"{f}.bin"
        p.write_bytes(f.encode())
        doc[f] = str(p)
    n.write_rows("collections", "col_v", [doc])
    return c, doc


@pytest.mark.parametrize("field", FIELDS)
def test_every_extractor_media_field_is_served(home, tmp_path, field):
    c, doc = _setup(tmp_path)
    r = c.get("/ui/media", params={"ns": "photos", "ref": doc[field]})
    assert r.status_code == 200, (field, r.text)
    assert r.content == field.encode()


def test_a_file_no_document_names_is_refused(home, tmp_path):
    c, _ = _setup(tmp_path)
    other = tmp_path / "secret.txt"
    other.write_text("no")
    assert c.get("/ui/media", params={"ns": "photos", "ref": str(other)}).status_code == 404


def test_the_media_fields_cover_every_url_field_the_extractors_write():
    import re
    from pathlib import Path

    from minipeek import extract

    src = Path(extract.__file__).read_text()
    written = set(re.findall(r'"([a-z_]+_url)"\]\s*=', src)) | set(re.findall(r'"([a-z_]+_url)":\s*str\(media', src))
    assert written and written <= set(extract.MEDIA_FIELDS), written - set(extract.MEDIA_FIELDS)
