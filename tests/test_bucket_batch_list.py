"""POST /v1/buckets/{b}/batches/list lists that bucket's batches alone, as Cloud's does; /v1/batches/list
lists every bucket's. An import made of many batches reads its progress from this list: each batch's
object_ids and progress, added up over the bucket's batches."""
from fastapi.testclient import TestClient

from minipeek.server import create_app
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: bl}]
buckets:
- {name: a, namespace: bl, schema: {properties: {text: {type: string}}}}
- {name: b, namespace: bl, schema: {properties: {text: {type: string}}}}
"""


def test_a_bucket_lists_only_its_own_batches(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("bl")
    c = TestClient(create_app(svc.store))
    H = {"X-Namespace": "bl"}
    made = {}
    for name, n in (("a", 3), ("b", 2)):
        objs = svc.create_objects(ns, name, [{"text": f"{name}{i}"} for i in range(n)])
        bid = ns.find("buckets", name)["bucket_id"]
        for o in objs:  # one object a batch: an import made of many batches
            r = c.post(f"/v1/buckets/{bid}/batches", headers=H, json={"object_ids": [o["object_id"]]})
            assert r.status_code < 300, r.text
        made[name] = bid
    a = c.post(f"/v1/buckets/{made['a']}/batches/list", headers=H).json()["results"]
    assert {x["bucket_id"] for x in a} == {made["a"]}
    assert sum(len(x["object_ids"]) for x in a) == 3
    by_name = c.post("/v1/buckets/b/batches/list", headers=H).json()["results"]
    assert {x["bucket_id"] for x in by_name} == {made["b"]} and len(by_name) == 2
    every = c.post("/v1/batches/list", headers=H).json()["results"]
    assert len(every) == 5
    assert c.post("/v1/buckets/nope/batches/list", headers=H).status_code == 404
