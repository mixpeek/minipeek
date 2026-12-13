"""A namespace's own models on Mixpeek's routes (POST /v1/namespaces/{namespace_id}/models and the routes beside it):
upload an archive, deploy it, and a rerank stage names it by model_id; a new process deploys it again (training spec R7)."""
import io
import tarfile

from fastapi.testclient import TestClient

from minipeek import embed
from minipeek.server import create_app
from minipeek.service import Service


def _archive(files=(("./config.json", b'{"architectures": ["BertForSequenceClassification"]}'),
                    ("./model.safetensors", b"\0" * 16), ("./._config.json", b"mac"))) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, body in files:
            info = tarfile.TarInfo(name)
            info.size = len(body)
            t.addfile(info, io.BytesIO(body))
    return buf.getvalue()


def test_upload_deploy_list_and_redeploy(home, monkeypatch):
    seen = {}
    monkeypatch.setattr(embed, "register_reranker", lambda name, repo, *a, **k: seen.__setitem__(name, repo))
    svc = Service()
    svc.create_namespace({"namespace_name": "md"})
    c = TestClient(create_app(svc.store))
    form = {"name": "flag-student", "version": "1.0.0", "model_format": "huggingface",
            "framework": "sentence-transformers", "task_type": "score"}
    r = c.post("/v1/namespaces/md/models", data=form, files={"file": ("m.tar.gz", _archive(), "application/gzip")})
    assert r.status_code == 200, r.text
    up = r.json()
    assert up["model_id"] == "flag-student_1_0_0" and up["deployment_status"] == "not_deployed"
    assert c.post("/v1/namespaces/md/models", data=form, files={"file": ("m.tar.gz", _archive())}).status_code == 409
    d = c.post("/v1/namespaces/md/models/flag-student_1_0_0/deploy").json()
    assert d["deployment_status"] == "deployed" and seen["flag-student_1_0_0"].endswith("/flag-student_1_0_0")
    got = c.get("/v1/namespaces/md/models/flag-student_1_0_0").json()["model"]
    assert got["deployed"] and got["task_type"] == "score" and len(got["model_hash"]) == 64 and "_path" not in got
    assert c.get("/v1/namespaces/md/models").json()["total"] == 1
    assert c.get("/v1/namespaces/md/models/available").json()["models"] == []
    # a new process deploys it again on first use of the namespace
    seen.clear()
    Service(svc.store).ns("md")
    assert "flag-student_1_0_0" in seen
    bad = c.post("/v1/namespaces/md/models", data={**form, "version": "2", "model_format": "pickle"},
                 files={"file": ("m.tar.gz", _archive())})
    assert bad.status_code == 422
    assert c.delete("/v1/namespaces/md/models/flag-student_1_0_0").json()["model_id"] == "flag-student_1_0_0"
    assert c.get("/v1/namespaces/md/models").json()["total"] == 0


def test_f1_rules_at_upload_and_on_a_retriever(home, monkeypatch):
    """Backend's F1: sentence-transformers' task_type is embed or score, the archive holds config.json and
    model.safetensors at its root (macOS ._* files skipped), and a rerank stage's `model` (model_id or name:version)
    must name an uploaded score model when the retriever is saved."""
    monkeypatch.setattr(embed, "register_reranker", lambda *a, **k: None)
    svc = Service()
    assert svc.apply_manifest("""version: '1.0'
namespaces: [{name: f1}]
buckets: [{name: b, namespace: f1, schema: {properties: {text: {type: string}}}}]
collections: [{name: c, namespace: f1, source: {type: bucket, bucket: b},
  feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: text}]}}]
""")["success"]
    c = TestClient(create_app(svc.store))
    form = {"name": "stu", "version": "e4", "model_format": "huggingface", "framework": "sentence-transformers"}
    r = c.post("/v1/namespaces/f1/models", data={**form, "task_type": "classification"}, files={"file": ("m", _archive())})
    assert r.status_code == 422 and "embed, score" in r.text
    r = c.post("/v1/namespaces/f1/models", data={**form, "task_type": "score"},
               files={"file": ("m", _archive((("./config.json", b"{}"),)))})
    assert r.status_code == 422 and "model.safetensors" in r.text
    assert c.post("/v1/namespaces/f1/models", data={**form, "task_type": "score"}, files={"file": ("m", _archive())}).status_code == 200
    assert c.post("/v1/namespaces/f1/models", data={**form, "name": "emb", "task_type": "embed"},
                  files={"file": ("m", _archive())}).status_code == 200

    def retr(model):
        return c.post("/v1/retrievers", headers={"X-Namespace": "f1"}, json={
            "retriever_name": f"r-{model.replace(':', '-')}", "collection_identifiers": ["c"], "input_schema": {"query": {"type": "string"}},
            "stages": [{"stage_name": "rr", "stage_id": "rerank", "stage_type": "sort", "parameters": {"model": model}}]})
    assert retr("stu:e4").status_code == 200 and retr("stu_e4").status_code == 200
    bad = retr("nope:v1")
    assert bad.status_code == 422 and "not uploaded" in bad.text
    assert "needs a score model" in retr("emb:e4").text


def test_an_uploaded_cross_encoder_runs_at_its_own_length(monkeypatch):
    """Training spec G20: a student trained at 384 tokens (its tokenizer's model_max_length) must score at 384; forcing
    512 moved long articles' scores by up to 0.79. With no max_tokens given, CrossEncoder gets no max_length and
    reads the model's own; a manifest's explicit max_tokens is still passed."""
    import sys
    import types

    made = []
    fake = types.ModuleType("sentence_transformers")
    fake.CrossEncoder = lambda repo, **kw: made.append(kw) or types.SimpleNamespace(predict=lambda *a, **k: [])
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    embed.register_reranker("own_len", "/models/student")
    embed.hf_reranker("own_len")
    embed.register_reranker("set_len", "/models/student", max_tokens=384)
    embed.hf_reranker("set_len")
    assert made == [{"revision": None}, {"revision": None, "max_length": 384}]
