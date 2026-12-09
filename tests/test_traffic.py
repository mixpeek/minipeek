"""minipeek marks its Mixpeek API calls internal only when the run is Mixpeek's own (MIXPEEK_TRAFFIC=internal), so an
outside user's calls stay customer traffic (12-09: a proof run's registry lookups paged as customer traffic)."""
import urllib.request

from minipeek import push
from minipeek.traffic import mixpeek_headers


def test_header_only_when_marked(monkeypatch):
    monkeypatch.delenv("MIXPEEK_TRAFFIC", raising=False)
    assert "X-Mixpeek-Traffic" not in mixpeek_headers()
    monkeypatch.setenv("MIXPEEK_TRAFFIC", "internal")
    assert mixpeek_headers({"A": "b"}) == {"User-Agent": "minipeek", "A": "b", "X-Mixpeek-Traffic": "internal"}


def test_push_sends_it(monkeypatch):
    monkeypatch.setenv("MIXPEEK_TRAFFIC", "internal")
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout=None):
        seen.update({k.lower(): v for k, v in req.header_items()})
        return Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    push._req("https://api.example", "k", "ns", "GET", "/v1/x")
    assert seen.get("x-mixpeek-traffic") == "internal" and seen.get("x-namespace") == "ns"
