"""api_call sends the request Mixpeek's stage sends (shared/retrievers/stages/apply/api_call/services.py): templates filled
at any depth of the body, every auth type, and on_error=remove."""
import json

import pytest

import minipeek.stages_all as sa
from minipeek.stages import Ctx, StageError

PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00"
       b"\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82")


def _ctx():
    ctx = Ctx.__new__(Ctx)
    ctx.meta, ctx.warnings, ctx.inputs = {}, [], {"prompt": "wave", "n": 3}
    return ctx


@pytest.fixture
def sent(monkeypatch):
    calls = []

    def http(url, method="GET", headers=None, body=None, timeout=10):
        calls.append({"url": url, "headers": headers or {}, "body": body})
        return 200, json.dumps({"request_id": "r1"}).encode()
    monkeypatch.setattr(sa, "_http", http)
    monkeypatch.setenv("FAL_AUTHORIZATION", "Key abc")
    return calls


def test_the_body_is_filled_at_any_depth_and_keeps_types(sent):
    p = {"url": "https://q.example/{{DOC.model}}", "method": "POST", "output_field": "fal",
         "body": {"image_url": "{{DOC.image_url}}", "opts": [{"seconds": "{{DOC.seconds}}", "n": "{{INPUT.n}}"}], "prompt": "{{INPUT.prompt}} to {{DOC.who}}"}}
    out = sa.api_call([{"document_id": "d", "model": "m/x", "image_url": "https://a/b.png", "seconds": 5, "who": "us"}], p, _ctx())
    assert sent[0]["url"] == "https://q.example/m/x"
    assert sent[0]["body"] == {"image_url": "https://a/b.png", "opts": [{"seconds": 5, "n": 3}], "prompt": "wave to us"}
    assert out[0]["fal"] == {"request_id": "r1"}


def test_a_picture_on_this_machine_is_sent_inline(sent, tmp_path):
    (tmp_path / "a.png").write_bytes(PNG)
    (tmp_path / "notes.txt").write_text("private")
    docs = [{"document_id": "d", "image_url": str(tmp_path / "a.png"), "other": str(tmp_path / "notes.txt")}]
    sa.api_call(docs, {"url": "https://q.example", "method": "POST", "body": {"i": "{{DOC.image_url}}", "o": "{{DOC.other}}"}}, _ctx())
    assert sent[0]["body"]["i"].startswith("data:image/png;base64,")
    assert sent[0]["body"]["o"] == str(tmp_path / "notes.txt")  # only media is ever read and sent


@pytest.mark.parametrize("auth,header", [
    ({"type": "custom_header", "key": "Authorization"}, {"Authorization": "Key abc"}),
    ({"type": "api_key"}, {"X-API-Key": "Key abc"}),
    ({"type": "bearer"}, {"Authorization": "Bearer Key abc"}),
    ({"type": "basic"}, {"Authorization": "Basic S2V5IGFiYw=="}),
])
def test_each_auth_type_sends_its_header(sent, auth, header):
    sa.api_call([{"document_id": "d"}], {"url": "https://q.example", "auth": {**auth, "secret_ref": "FAL_AUTHORIZATION"}}, _ctx())
    assert sent[0]["headers"] == header


def test_a_missing_secret_stops_the_call_and_remove_drops_the_document(sent, monkeypatch):
    monkeypatch.delenv("FAL_AUTHORIZATION")
    p = {"url": "https://q.example", "auth": {"type": "custom_header", "key": "Authorization", "secret_ref": "FAL_AUTHORIZATION"}}
    with pytest.raises(StageError, match="FAL_AUTHORIZATION"):
        sa.api_call([{"document_id": "d"}], {**p, "on_error": "raise"}, _ctx())
    assert sa.api_call([{"document_id": "d"}], {**p, "on_error": "remove"}, _ctx()) == []
    assert sent == []
