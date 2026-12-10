"""import-mvs stops on a failed manifest apply with the apply's own errors, before any GET or upsert (studio-plg,
12-10: a key that can't delete namespaces made apply answer success=false, and the import stopped on a bare 404)."""
import pytest

from minipeek import mvs_import, push


def test_a_failed_apply_is_the_error(monkeypatch, tmp_path):
    calls = []

    def fake_req(api, key, ns, method, path, body=None, **kw):
        calls.append((method, path))
        if path == "/v1/manifest/apply":
            return {"success": False, "failed_count": 1,
                    "errors": [{"error": "This API key cannot delete namespaces, so namespace x would be an orphan"}]}
        raise AssertionError(f"no call after a failed apply, got {method} {path}")

    monkeypatch.setattr(mvs_import, "_req", fake_req)
    monkeypatch.setattr(mvs_import, "locate", lambda d, n=None: (type("P", (), {"root": tmp_path, "head": lambda s, i: 0})(), "ns1"))
    monkeypatch.setattr(mvs_import, "read_points", lambda plane, ns: {})
    (tmp_path / "namespace.manifest.yaml").write_text("version: '1.0'\nparameters: [{name: namespace, default: x}]\n")
    with pytest.raises(push.PushError) as e:
        mvs_import.import_dataset(tmp_path, "https://api.example", key="k", target="x")
    assert "cannot delete namespaces" in str(e.value) and calls == [("POST", "/v1/manifest/apply")]
