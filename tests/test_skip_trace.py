"""on_error=skip leaves a trace, as Mixpeek's api_call and web_scrape now do: the stage's metadata counts and names
each skipped document with its URL and error, the run's warnings carry one line, and a retriever enrichment counts
the skipped calls in the batch's record. An http_api item's id field is mappable as http_api_<id field>."""
from minipeek.stages import Ctx
from minipeek.stages_all import api_call


def test_a_skipped_call_is_named(monkeypatch):
    import minipeek.stages_all as sa

    def boom(*a, **k):
        raise RuntimeError("HTTP 404")
    monkeypatch.setattr(sa, "_http", boom)
    ctx = Ctx.__new__(Ctx)
    ctx.meta, ctx.warnings, ctx.inputs = {}, [], {}
    out = api_call([{"document_id": "d1"}, {"document_id": "d2"}],
                   {"url": "https://example.invalid/x", "on_error": "skip"}, ctx)
    assert len(out) == 2 and ctx.meta["skipped_on_error_count"] == 2
    assert ctx.meta["skipped_on_error"][0] == {"document_id": "d1", "url": "https://example.invalid/x", "error": "HTTP 404"}
    assert ctx.warnings == ["api_call: 2 document(s) passed through without the field under on_error=skip; "
                            "first: https://example.invalid/x: HTTP 404"]
