"""An extractors: entry minipeek cannot declare used to leave only a generic "not available here" on the collection that
uses it, and an unreadable registry read as "no such plugin record". Apply now names the reason on the collection, and
a registry that could not be read at all fails the entry instead of skipping it."""
import json
import urllib.request

from minipeek import manifest, registry

M = """version: '1.0'
namespaces: [{name: ns1}]
extractors:
  - {name: nobody, version: v1, namespace: ns1, source: {marketplace: nobody}}
buckets: [{name: b, namespace: ns1, schema: {properties: {t: {type: string}}}}]
collections:
  - {name: c, namespace: ns1, source: {type: bucket, bucket: b}, feature_extractor: {name: nobody, version: v1, input_mappings: {text: t}}}
"""


def test_a_collection_on_an_extractor_minipeek_skipped_fails_naming_why(tmp_path, monkeypatch):
    f = tmp_path / "models.json"
    f.write_text(json.dumps({"models": [], "plugins": []}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    from minipeek.service import Service
    from minipeek.store import Store

    out = manifest.apply(Service(Store()), M)
    coll = next(r for r in out["resources"] if r["resource_type"] == "collection")
    assert not out["success"] and coll["status"] == "failed"
    assert "no plugin record nobody@v1" in coll["error"], coll["error"]


def test_a_registry_that_could_not_be_read_fails_the_entry_and_says_so(tmp_path, monkeypatch):
    monkeypatch.delenv("MINIPEEK_REGISTRY_CATALOG", raising=False)
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))

    def down(*a, **k):
        raise OSError("network unreachable")

    monkeypatch.setattr(urllib.request, "urlopen", down)
    got = manifest.declare_extractors([{"name": "nobody", "version": "v1", "source": {"marketplace": "nobody"}}])
    assert [(n, s) for n, s, _ in got] == [("nobody", "failed")]
    assert "could not be read" in got[0][2] and "network unreachable" in got[0][2]
    assert registry.unreadable()


def test_a_readable_registry_without_the_record_still_skips(tmp_path, monkeypatch):
    f = tmp_path / "models.json"
    f.write_text(json.dumps({"models": [], "plugins": []}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    got = manifest.declare_extractors([{"name": "nobody", "version": "v1", "source": {"marketplace": "nobody"}}])
    assert [(n, s) for n, s, _ in got] == [("nobody", "skipped")] and registry.unreadable() is None
