"""Publishing against a stand-in API on this machine: what minipeek sends, and what it refuses to send. These prove
nothing about Mixpeek Cloud; tests/test_publish_live.py checks public, private and Cloud execution against the real API.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from zipfile import ZipFile

import pytest
import yaml

from minipeek import cli, publish
from minipeek.push import PushError


@pytest.fixture
def folder(tmp_path):
    d = tmp_path / "rec"
    (d / "__pycache__").mkdir(parents=True)
    (d / "plugin.yaml").write_text("name: my_cuts\nversion: v1\ndescription: finds cuts\n")
    (d / "run.py").write_text("def run(): ...\n")
    (d / ".env").write_text("KEY=secret")
    (d / "__pycache__" / "run.pyc").write_bytes(b"x")
    return d


@pytest.fixture
def cloud():
    """An API that takes a submission and keeps what it was sent."""
    seen = {"calls": [], "echo": True, "status": "stored"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): ...

        def _do(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen["calls"].append((self.command, self.path, self.headers.get("Authorization"), body))
            out = {}
            if self.path.endswith("/uploads"):
                want = json.loads(body)["visibility"]
                if want == "public" and self.headers["Authorization"] != "Bearer admin":
                    self.send_response(403)
                    self.end_headers()
                    self.wfile.write(b"public needs an admin key; publish it private")
                    return
                out = {"submission_id": "sub_1", "presigned_url": f"http://127.0.0.1:{srv.server_port}/put?sig=s",
                       **({"visibility": want} if seen["echo"] else {})}
            elif self.path.endswith("/confirm"):
                out = {"status": seen["status"], "message": "ok", "problems": ["a tie"] if seen["status"] == "rejected" else []}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())

        do_POST = do_PUT = _do

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"submission": {"status": seen["steps"].pop(0)}}).encode())

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    seen["url"] = f"http://127.0.0.1:{srv.server_port}"
    yield seen
    srv.shutdown()


def test_private_sends_the_folder_and_the_key_stays_with_the_api(folder, cloud):
    r = publish.publish(folder, cloud["url"], "k")
    assert (r["visibility"], r["status"], r["refused"], r["files"]) == ("private", "stored", False, ["plugin.yaml", "run.py"])
    assert r["runs_on"].startswith("Mixpeek")
    (folder / "plugin.yaml").write_text("name: my_cuts\nversion: v1\ncode: run.py\nresources: {cpu: 1}\n")
    assert "brings code, resources" in publish.plan(folder)["runs_on"]
    (folder / "plugin.yaml").write_text("name: my_cuts\nversion: v1\ndescription: finds cuts\n")
    (_, _, a1, first), (verb, _, a2, zipped), (_, path, a3, _) = cloud["calls"]
    assert json.loads(first)["visibility"] == "private" and (a1, a3) == ("Bearer k", "Bearer k")
    assert verb == "PUT" and a2 is None and path.endswith("/uploads/sub_1/confirm")
    assert ZipFile(BytesIO(zipped)).namelist() == ["plugin.yaml", "run.py"]
    assert publish.plan(folder)["archive"] == zipped  # the same files are the same version


def target_report(**over) -> dict:
    """A score.yaml the registry's validator lists: 20 held-out sources, a baseline and a published method beaten."""
    items = lambda v: {f"s{i}/a": v for i in range(20)}  # noqa: E731
    rep = {"winner": "a", "verdict": {"wins": True}, "code_hash": "c" * 64, "commit": "0" * 40, "date": "2026-12-22",
           "cost_per_item_usd": 0.0, "rerun": items(1.0), "not_tried": ["a larger model: no licence"],
           "looked_at": {"by": "reviewer", "built_by": "builder", "sources": ["s0", "s1", "s2"]},
           "test": {"name": "cuts", "version": "v1", "measure": "cut_f1", "truth": "person",
                    "frozen_at": "2026-12-20T09:00:00Z", "first_trial_at": "2026-12-20T10:00:00Z"},
           "candidates": {"a": {"kind": "ours", "items": items(1.0)}, "pub": {"kind": "published", "items": items(0.5)},
                          "base": {"kind": "baseline", "items": items(0.1)}}}
    return {**rep, **over}


def test_public_needs_scores_and_the_api_decides_who_may(folder, cloud):
    with pytest.raises(PushError, match="held-out scores"):
        publish.publish(folder, cloud["url"], "admin", public=True)
    assert not cloud["calls"]
    (folder / "score.yaml").write_text(yaml.safe_dump(target_report()))
    with pytest.raises(PushError, match="403.*private"):
        publish.publish(folder, cloud["url"], "k", public=True)
    assert publish.publish(folder, cloud["url"], "admin", public=True)["visibility"] == "public"


def test_a_public_one_is_followed_to_the_end(cloud):
    cloud["steps"] = ["checking", "checking", "landing", "building", "published"]
    said = []
    assert publish.wait(cloud["url"], "k", "sub_1", 30, said.append, every=0)["status"] == "published"
    assert said == ["1/4 checking", "2/4 landing", "3/4 building", "4/4 published"]
    cloud["steps"] = ["building"]
    assert publish.wait(cloud["url"], "k", "sub_1", 0, said.append)["status"] == "building"  # time is up


def test_an_api_that_ignores_the_visibility_gets_no_files(folder, cloud):
    cloud["echo"] = False
    with pytest.raises(PushError, match="nothing was sent"):
        publish.publish(folder, cloud["url"], "k")
    assert [c[0] for c in cloud["calls"]] == ["POST"]


def test_what_cannot_be_sent(folder, tmp_path):
    (folder / "weights").symlink_to(tmp_path)
    with pytest.raises(PushError, match="is a link"):
        publish.plan(folder)
    (folder / "weights").unlink()
    (folder / "plugin.yaml").write_text("name: my_cuts\nversion: v1\nvisibility: public\n")
    with pytest.raises(PushError, match="add --public"):
        publish.plan(folder)
    (folder / "plugin.yaml").write_text("name: my-cuts\nversion: v1\n")
    with pytest.raises(PushError, match="underscores"):
        publish.plan(folder)
    with pytest.raises(PushError, match="no plugin.yaml"):
        publish.plan(tmp_path)


def test_the_command(folder, cloud, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("MIXPEEK_API_KEY", raising=False)
    args = ["publish", str(folder), "--api", cloud["url"]]
    assert cli.main([*args, "--dry-run"]) == 0 and not cloud["calls"]
    assert "archive" not in json.loads(capsys.readouterr().out)
    assert cli.main(args) == 4 and "MIXPEEK_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("MIXPEEK_API_KEY", "k")
    assert cli.main(args) == 0
    cloud["status"] = "rejected"
    assert cli.main(args) == 2 and "a tie" in capsys.readouterr().out
