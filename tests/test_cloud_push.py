"""minipeek push, end to end against a fake Mixpeek: an agent with no key signs up, is told the person's two steps,
reruns, and lands a namespace whose retriever answers as it does here. Nothing it prints holds the key.

Found 2026-12-15 walking the minipeek to Mixpeek move as an agent: push with no key died on a KeyError traceback,
a new signup's 403 came back as a traceback too, the push reported success for a MiniLM collection Mixpeek never
fills (its batch path embeds text with E5 only) and whose retriever answers nothing (MiniLM is not served at query
time), and nothing compared the two sides.
"""

import json
import os
import stat

import pytest
import yaml

from minipeek import cloud
from minipeek.service import Service
from minipeek.store import Store

KEY = "mxp_sk_" + "x" * 40

MANIFEST = """
version: "1.0"
metadata: {name: notes}
parameters:
  - {name: namespace, type: string, default: notes}
namespaces:
  - {name: "${{ params.namespace }}", feature_extractors: [{name: text_extractor, version: v1}]}
buckets:
  - name: notes
    namespace: ${{ params.namespace }}
    schema: {properties: {body: {type: text, required: true}, note_id: {type: string, required: true}}}
    unique_key: {fields: [note_id], default_policy: upsert}
collections:
  - name: notes_text
    namespace: ${{ params.namespace }}
    source: {type: bucket, bucket: notes}
    feature_extractor:
      feature_extractor_name: text_extractor
      version: v1
      input_mappings: {text: body}
      field_passthrough: [{source_path: note_id}]
      MODEL
retrievers:
  - name: search
    namespace: ${{ params.namespace }}
    collections: [notes_text]
    input_schema: {query: {type: text, required: true}}
    stages:
      - stage_name: find
        stage_id: feature_search
        stage_type: filter
        parameters:
          searches:
            - feature_uri: mixpeek://text_extractor@v1/OUTPUT
              query: {input_mode: text, value: "{{INPUT.query}}"}
              top_k: 5
          final_top_k: 5
seed:
  - bucket: notes
    objects:
      - {note_id: n01, texts: {body: "The dog sleeps all afternoon on the warm kitchen floor."}}
      - {note_id: n02, texts: {body: "Slow-roasted tomatoes with garlic make a quick pasta sauce."}}
"""


def _manifest(minilm=False):
    m = MANIFEST.replace("MODEL", "parameters: {embedding_model: all_minilm_l6_v2_v1}" if minilm else "")
    return m.replace("OUTPUT", "all_minilm_l6_v2_v1" if minilm else "multilingual_e5_large_instruct_v1")


@pytest.fixture
def svc(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    monkeypatch.setenv("MINIPEEK_POLL_S", "0")
    monkeypatch.delenv("MIXPEEK_API_KEY", raising=False)
    s = Service(Store(tmp_path / "home"))
    s.apply_manifest(_manifest())
    return s


class FakeMixpeek:
    """Signup, quote, validate, apply and execute, as api.mixpeek.com answers them. `active` flips the signup."""

    def __init__(self, svc, active=False):
        self.svc, self.active, self.calls, self.signups = svc, active, [], []

    def __call__(self, api, method, path, key=None, body=None, raw=None, ns=None, query="", **_):
        self.calls.append((method, path, query))
        if path == "/v1/signup/agent":
            self.signups.append(body)
            return 200, {"api_key": KEY, "organization_id": "org_1", "card_setup_url": "https://pay.example/cs_1",
                         "status": "pending_confirmation"}
        assert key == KEY
        if path == "/v1/organizations/billing/estimate":  # answers before activation, as Mixpeek does
            assert yaml.safe_load(body["manifest"])["buckets"][0]["name"] == "notes"
            return 200, {"manifest_quote": {"index_usd": 0.05, "monthly_usd": 0.002, "unpriced_collections": []}}
        if not self.active:
            return 403, {"error": {"message": "not active", "details": {
                "error_code": "agent_signup_not_active", "missing": ["card_on_file", "email_confirmed"],
                "card_setup_url": "https://pay.example/cs_1"}}}
        if path == "/v1/manifest/validate":
            return 200, {"valid": True, "errors": [], "warnings": []}
        if path == "/v1/manifest/apply":
            if "dry_run=true" in query:
                return 200, {"success": True, "resources": [{"resource_type": "bucket", "name": "notes",
                                                             "status": "would_create"}]}
            return 200, {"success": True, "created_count": 4, "resources": [
                {"resource_type": "namespace", "name": "notes", "status": "created"},
                {"resource_type": "retriever", "name": "search", "status": "created"}],
                "seed_batches": [{"bucket": "notes", "status": "COMPLETED", "documents_written": 2}]}
        if path.startswith("/v1/namespaces/"):
            return 200, {"namespace_id": "ns_cloud"}
        if path.endswith("/execute"):
            local = self.svc.execute(self.svc.ns("notes"), "search", {"inputs": body["inputs"], "limit": 10})
            return 200, {"documents": [{**d, "document_id": "doc_cloud_" + d["note_id"]} for d in local["documents"]]}
        raise AssertionError(path)


def test_no_key_and_no_email_says_how_to_get_one(svc):
    code, r = cloud.push(svc, "notes", "https://api", say=print)
    assert code == cloud.NEEDS_KEY and r["status"] == "needs_key"
    assert "--email" in r["next"] and "--accept-terms" in r["next"]


def test_signup_then_wait_then_resume(svc, monkeypatch, capsys):
    fake = FakeMixpeek(svc)
    monkeypatch.setattr(cloud, "_http", fake)
    code, r = cloud.push(svc, "notes", "https://api", email="dev@example.com", accept_terms=True, template="notes-demo",
                         say=print)
    assert code == cloud.WAITING and r["status"] == "waiting_for_person"
    # the cloud knows where the signup came from
    assert fake.signups == [{"email": "dev@example.com", "accept_terms": True, "source": "minipeek",
                             "agent_name": "minipeek", "template": "notes-demo"}]
    # exactly the person's two steps, with the URL
    assert len(r["person_must"]) == 2 and "https://pay.example/cs_1" in r["person_must"][0]
    assert "dev@example.com" in r["person_must"][1]
    assert next(s for s in r["steps"] if s["step"] == "quote")["index_usd"] == 0.05
    # the key is saved like connections.json, readable by the owner only, and never shown
    p = svc.store.root / "cloud.json"
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    out = capsys.readouterr().out + json.dumps(r)
    assert KEY not in out
    # the person finishes; the same command, with no email this time, resumes from the saved key
    fake.active = True
    code, r = cloud.push(svc, "notes", "https://api", say=print)
    assert code == cloud.DONE, r
    assert len(fake.signups) == 1  # never a second signup
    assert r["person_must"] == []
    v = next(s for s in r["steps"] if s["step"] == "verify")
    assert v["same_top"] and v["matched_on"] == ["note_id"]
    assert r["reach"]["namespace_id"] == "ns_cloud"
    assert KEY not in json.dumps(r) + capsys.readouterr().out


def test_wait_polls_until_the_person_is_done(svc, monkeypatch):
    fake = FakeMixpeek(svc)
    n = {"probes": 0}

    def flip(api, method, path, *rest, **kw):
        if path == "/v1/manifest/validate":
            n["probes"] += 1
            fake.active = n["probes"] >= 3
        return fake(api, method, path, *rest, **kw)

    monkeypatch.setattr(cloud, "_http", flip)
    monkeypatch.setattr(cloud.time, "sleep", lambda s: None)
    code, r = cloud.push(svc, "notes", "https://api", email="dev@example.com", accept_terms=True, wait=60)
    assert code == cloud.DONE and n["probes"] == 3


def test_a_minilm_manifest_is_refused_before_anything_is_sent(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    monkeypatch.setenv("MIXPEEK_API_KEY", KEY)
    s = Service(Store(tmp_path / "home"))
    s.apply_manifest(_manifest(minilm=True))
    sent = []
    monkeypatch.setattr(cloud, "_http", lambda *a, **k: sent.append(a) or (500, {}))
    code, r = cloud.push(s, "notes", "https://api")
    assert code == cloud.REFUSED and r["status"] == "refused_gaps" and sent == []
    gaps = r["steps"][0]["gaps"]
    assert any("never filled" in g["what"] and "--documents" in g["fix"] for g in gaps)
    assert any("not serve it in real time" in g["what"] for g in gaps)


def test_documents_lift_the_extraction_gap_but_not_the_query_gap():
    m = yaml.safe_load(_manifest(minilm=True).replace("${{ params.namespace }}", "notes"))
    found = cloud.gaps(m, documents=True)
    assert not any("never filled" in g["what"] for g in found)
    assert any("real time" in g["what"] for g in found)
    assert cloud.gaps(yaml.safe_load(_manifest().replace("${{ params.namespace }}", "notes")), documents=False) == []


def test_dry_run_writes_nothing(svc, monkeypatch):
    monkeypatch.setenv("MIXPEEK_API_KEY", KEY)
    fake = FakeMixpeek(svc, active=True)
    monkeypatch.setattr(cloud, "_http", fake)
    code, r = cloud.push(svc, "notes", "https://api", dry_run=True)
    assert code == cloud.DONE and r["status"] == "dry_run"
    applies = [c for c in fake.calls if c[1] == "/v1/manifest/apply"]
    assert applies and all("dry_run=true" in q for _, _, q in applies)
    assert not any(c[1].endswith("/execute") for c in fake.calls)


def test_over_budget_is_refused_before_apply(svc, monkeypatch):
    monkeypatch.setenv("MIXPEEK_API_KEY", KEY)
    fake = FakeMixpeek(svc, active=True)
    monkeypatch.setattr(cloud, "_http", fake)
    code, r = cloud.push(svc, "notes", "https://api", max_usd=0.01)
    assert code == cloud.REFUSED and r["status"] == "over_budget"
    assert not any(c[1] == "/v1/manifest/apply" for c in fake.calls)


def test_a_failed_seed_batch_is_not_reported_as_success(svc, monkeypatch):
    monkeypatch.setenv("MIXPEEK_API_KEY", KEY)
    fake = FakeMixpeek(svc, active=True)

    def failing(api, method, path, *rest, **kw):
        code, r = fake(api, method, path, *rest, **kw)
        if path == "/v1/manifest/apply" and "dry_run" not in kw.get("query", ""):
            r["seed_batches"] = [{"bucket": "notes", "status": "COMPLETED_WITH_ERRORS", "failed_objects": 2}]
        return code, r

    monkeypatch.setattr(cloud, "_http", failing)
    code, r = cloud.push(svc, "notes", "https://api")
    assert code == cloud.ERROR and r["status"] == "seed_failed"


def test_a_degraded_cloud_answer_is_named(svc, monkeypatch):
    monkeypatch.setenv("MIXPEEK_API_KEY", KEY)
    fake = FakeMixpeek(svc, active=True)

    def degraded(api, method, path, *rest, **kw):
        if path.endswith("/execute"):
            return 200, {"status": "degraded", "documents": [],
                         "degraded": [{"reason": "real-time inference for 'm' is turned off on this deployment"}]}
        return fake(api, method, path, *rest, **kw)

    monkeypatch.setattr(cloud, "_http", degraded)
    code, r = cloud.push(svc, "notes", "https://api")
    v = next(s for s in r["steps"] if s["step"] == "verify")
    assert code == cloud.ERROR and not v["ok"] and "turned off" in v["summary"]


def test_scrub_hides_keys_everywhere():
    assert cloud.scrub({"api_key": KEY, "x": [f"Bearer {KEY}"]}) == {"x": ["Bearer mxp_sk_<hidden>"]}
