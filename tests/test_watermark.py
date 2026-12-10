"""TrustMark watermarks: embed carries a bit payload, decode returns {present, payload}, and image_extractor's
watermark parameter writes that on each document. TrustMark itself is faked here; a real round trip with variant Q
and BCH_SUPER recovered the 32-bit payload (padded to BCH_SUPER's 40 data bits) and read a clean image as absent."""
import pytest

from minipeek import watermark as wm


class FakeTM:
    def encode(self, im, bits, MODE="binary"):
        im.info["bits"] = bits
        return im

    def decode(self, im, MODE="binary"):
        return ("0110" + "0" * 36, True, None)


def test_embed_and_decode(monkeypatch):
    import io

    from PIL import Image

    monkeypatch.setattr(wm, "_tm", lambda *a: FakeTM())
    b = io.BytesIO()
    Image.new("RGB", (32, 32)).save(b, "PNG")
    assert wm.embed(b.getvalue(), "0110")[:4] == b"\x89PNG"
    assert wm.decode(b.getvalue())["payload"].startswith("0110")
    with pytest.raises(wm.WatermarkError):
        wm.embed(b.getvalue(), "01x")
