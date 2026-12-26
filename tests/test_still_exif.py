"""read_exif: a still's capture time, place and camera come from its EXIF, nulls when it has none."""

from fractions import Fraction

import pytest

from minipeek import extract

PIL = pytest.importorskip("PIL")


def _still(tmp_path, name, exif=None):
    from PIL import Image

    path = tmp_path / name
    img = Image.new("RGB", (64, 48), (90, 120, 200))
    if exif is None:
        img.save(path, "JPEG")
    else:
        img.save(path, "JPEG", exif=exif)
    return str(path)


def _run(path, read_exif=True):
    row = {"object_id": "obj_1", "image": path}
    coll = {"collection_id": "col_1", "collection_name": "photos"}
    fe = {"input_mappings": {"image": "image"}}
    p = {"read_exif": True} if read_exif else {}
    return extract._multimodal_still(row, coll, fe, p, False, "vec", None)[0]


def test_a_photo_with_exif_gets_time_place_size_and_camera(tmp_path):
    from PIL import Image

    exif = Image.Exif()
    exif[271] = "Canon"
    exif[272] = "EOS R6"
    exif[306] = "2020:01:01 00:00:00"  # DateTime, the file's change time
    exif[0x8769] = {36867: "2024:07:04 18:30:05", 36881: "-04:00"}  # DateTimeOriginal, its offset
    # 40 deg 26' 46.8" N, 79 deg 58' 55.2" W (Pittsburgh)
    exif[0x8825] = {
        1: "N",
        2: (Fraction(40), Fraction(26), Fraction(468, 10)),
        3: "W",
        4: (Fraction(79), Fraction(58), Fraction(552, 10)),
    }
    d = _run(_still(tmp_path, "with.jpg", exif))
    assert d["taken_at"] == "2024-07-04T18:30:05-04:00"
    assert d["latitude"] == pytest.approx(40.4463333, abs=1e-6)
    assert d["longitude"] == pytest.approx(-79.982, abs=1e-6)
    assert (d["width"], d["height"]) == (64, 48)
    assert d["camera"] == "Canon EOS R6"


def test_a_photo_with_no_exif_writes_nulls_and_its_size(tmp_path):
    d = _run(_still(tmp_path, "bare.jpg"))
    assert {k: d[k] for k in extract.EXIF_FIELDS} == {
        "taken_at": None,
        "latitude": None,
        "longitude": None,
        "width": 64,
        "height": 48,
        "camera": None,
    }


def test_without_the_option_nothing_is_read(tmp_path):
    d = _run(_still(tmp_path, "bare.jpg"), read_exif=False)
    assert not any(k in d for k in extract.EXIF_FIELDS)
