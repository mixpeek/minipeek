"""/readyz turns 200 only once every namespace's documents have been read.

After a restart of a 6,700-photo store (2026-12-26) /healthz said ok about 100 s in, while the first list still
waited on reading the namespace, so a client that waited for /healthz still met the slow first read.
"""
import threading
import time

H = {"Authorization": "Bearer local"}


def test_readyz_waits_for_the_namespaces_and_healthz_says_so(home, monkeypatch):
    from fastapi.testclient import TestClient

    from minipeek import store as store_mod
    from minipeek.server import create_app
    from minipeek.store import Store

    st = Store()
    st.create_namespace({"namespace_name": "photos"})
    gate = threading.Event()
    real = store_mod.Namespace._sync

    def slow_sync(self):
        gate.wait(10)
        return real(self)

    monkeypatch.setattr(store_mod.Namespace, "_sync", slow_sync)
    c = TestClient(create_app(Store()))
    assert c.get("/healthz").status_code == 200
    assert c.get("/healthz").json()["ready"] is False
    for _ in range(100):  # the warm-up counts the namespaces first
        r = c.get("/readyz")
        if r.json()["namespaces"] is not None:
            break
        time.sleep(0.05)
    assert r.status_code == 503 and r.json()["namespaces"] == 1
    gate.set()
    for _ in range(100):
        if c.get("/readyz").status_code == 200:
            break
        time.sleep(0.05)
    r = c.get("/readyz")
    assert r.status_code == 200 and r.json()["namespaces_loaded"] == 1
    assert c.get("/healthz").json()["ready"] is True
