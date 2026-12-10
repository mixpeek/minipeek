"""A namespace's own models on Mixpeek's routes (POST /v1/namespaces/{namespace_id}/models and the routes beside it):
upload an archive, deploy it, and a rerank stage names it by model_id; a new process deploys it again (mxp-presales R7)."""
import io
import tarfile

from fastapi.testclient import TestClient

from minipeek import embed
from minipeek.server import create_app
from minipeek.service import Service


def _archive() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, body in (("student/config.json", b'{"architectures": ["BertForSequenceClassification"]}'),
                           ("student/model.safetensors", b"\0" * 16)):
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
    assert d["deployment_status"] == "deployed" and seen["flag-student_1_0_0"].endswith("/student")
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
