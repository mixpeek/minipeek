"""Publishing against the real Mixpeek API. Three separate claims, each its own test:

1. Public publication is admin-only: a non-admin key asking for public gets no submission and sends no files.
2. Private storage: a non-admin key's extractor is stored for that key's organization, and the public catalog does
   not list it.
3. Cloud execution: a manifest naming that private extractor runs in a Cloud namespace and a document carries the
   field the extractor wrote.

tests/test_publish.py checks the same calls against a stand-in API on this machine. That proves what minipeek sends
and what it refuses, and nothing about what Mixpeek Cloud does. These tests prove the Cloud side.

They run only with MINIPEEK_LIVE_KEY set to a key that is NOT an admin key (MINIPEEK_LIVE_API picks the API,
default https://api.mixpeek.com). Each run publishes a new private version, so they are not part of the offline suite.

Today 2 and 3 are expected to fail: the upload route does not yet confirm the visibility it was asked for, and
minipeek sends no files to an API that does not. They are marked xfail(strict=True), so the day Cloud confirms it
these tests turn red until the mark is removed.
"""
import json
import os
import time
import urllib.request

import pytest

from minipeek import publish
from minipeek.push import PushError

KEY = os.environ.get("MINIPEEK_LIVE_KEY")
API = os.environ.get("MINIPEEK_LIVE_API", "https://api.mixpeek.com")
pytestmark = pytest.mark.skipif(not KEY, reason="live: set MINIPEEK_LIVE_KEY to a non-admin Mixpeek key")
CONFIRMS = "the upload route does not confirm visibility yet, so minipeek sends no files"


@pytest.fixture
def record(tmp_path):
    version = "v" + time.strftime("%Y%m%d%H%M%S")
    d = tmp_path / "rec"
    d.mkdir()
    (d / "plugin.yaml").write_text(
        f"name: minipeek_live_probe\nversion: {version}\ndescription: writes a constant, to test publishing\n")
    (d / "score.yaml").write_text("truth: source\n")
    return d, version


def _public_names() -> set[str]:
    req = urllib.request.Request(f"{API}/v1/discovery/models?limit=500")
    with urllib.request.urlopen(req, timeout=60) as r:
        body = json.load(r)
    rows = body.get("results") or body.get("models") or body.get("data") or []
    return {m.get("name") or m.get("model_id") or "" for m in rows}


def test_public_publication_is_refused_for_a_non_admin_key(record):
    folder, _ = record
    with pytest.raises(PushError) as e:
        publish.publish(folder, API, KEY, public=True)
    assert "403" in str(e.value) or "nothing was sent" in str(e.value)
    assert "minipeek_live_probe" not in _public_names()


@pytest.mark.xfail(strict=True, reason=CONFIRMS, raises=PushError)
def test_a_private_extractor_is_stored_for_the_keys_organization_only(record):
    folder, version = record
    r = publish.publish(folder, API, KEY)
    assert (r["visibility"], r["refused"]) == ("private", False)
    sub = publish._req(API, KEY, None, "GET", f"/v1/extractors/submissions/{r['submission_id']}")
    assert (sub.get("submission") or sub).get("version") == version
    assert "minipeek_live_probe" not in _public_names()


@pytest.mark.xfail(strict=True, reason=CONFIRMS, raises=PushError)
def test_cloud_runs_the_private_extractor_from_an_exported_manifest(record):
    folder, _ = record
    r = publish.publish(folder, API, KEY)
    assert r["status"] in ("stored", "published")
    pytest.fail("not built yet: apply a manifest naming the stored extractor in a Cloud namespace, ingest one object, "
                "and read the field it wrote. It needs the private publish above to work first.")
