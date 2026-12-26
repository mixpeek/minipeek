"""A media route answers a still no wider than ?w=, so a grid of small tiles loads small pictures.

amux Photos (2026-12-26): the only picture a library holds is the 1,024 px preview, 26 to 108 KB each, and a grid of
200 px tiles loaded about five times the pixels it showed.
"""
import io

from PIL import Image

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
    pic = tmp_path / "preview.jpg"
    buf = io.BytesIO()
    Image.effect_noise((1024, 768), 64).convert("RGB").save(buf, "JPEG", quality=90)
    pic.write_bytes(buf.getvalue())
    n.write_rows("collections", "col_p", [{"document_id": "d1", "thumbnail_url": str(pic)}])
    return c, n, str(pic)


def _size(body: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(body)) as img:
        return img.size


def test_ui_media_answers_the_width_asked_for(home, tmp_path):
    c, n, pic = _setup(tmp_path)
    full = c.get("/ui/media", params={"ns": "photos", "ref": pic})
    small = c.get("/ui/media", params={"ns": "photos", "ref": pic, "w": 200})
    assert full.status_code == small.status_code == 200
    assert _size(full.content) == (1024, 768)
    assert _size(small.content) == (200, 150)
    assert len(small.content) * 5 < len(full.content)
    again = c.get("/ui/media", params={"ns": "photos", "ref": pic, "w": 200})
    assert again.content == small.content  # made once, then served from the cache
    assert list((tmp_path / "cache" / "thumbs").rglob("*.jpg"))


def test_the_presigned_media_link_takes_the_width_too(home, tmp_path):
    from minipeek import links

    c, n, pic = _setup(tmp_path)
    r = c.get(links.media_path(n.id), params={"ref": pic, "w": 320})
    assert r.status_code == 200 and _size(r.content) == (320, 240)


def test_a_width_wider_than_the_picture_serves_the_picture(home, tmp_path):
    c, _, pic = _setup(tmp_path)
    r = c.get("/ui/media", params={"ns": "photos", "ref": pic, "w": 2048})
    assert _size(r.content) == (1024, 768)


def test_a_width_out_of_range_is_refused(home, tmp_path):
    c, _, pic = _setup(tmp_path)
    assert c.get("/ui/media", params={"ns": "photos", "ref": pic, "w": 3}).status_code == 422
