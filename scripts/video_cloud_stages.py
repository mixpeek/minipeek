"""The video lifecycle proof's Cloud stages, with Mixpeek extracting the videos itself (Ethan, 12-09: "Yes, run it").

minipeek embeds video with SigLIP, its local stand-in for Vertex multimodal embedding, so push refuses those vectors
and the proof's confirm and Cloud integrity stages were blocked. Here the winning namespace's manifest is pushed, the
clips are uploaded through Mixpeek's bucket upload API (create_object_on_confirm), Mixpeek extracts them with Vertex,
and then:

- confirm: the held-out searches (the proof's held() third) run on Mixpeek's retriever and are scored with the same
  scorer as the local run;
- integrity (Cloud -> minipeek): Mixpeek's .mvs export of the collection is loaded into a fresh minipeek namespace and
  every document's field and vector digests must equal the export's. Equality with the local SigLIP vectors is not
  expected: they come from a different model.

    MIXPEEK_API_KEY=... python scripts/video_cloud_stages.py --work <the proof's work dir> [--out docs/...json]

Billed on Mixpeek: video_search at 0.045 USD a minute (12-09 rate card), about 0.61 USD for the 811 s of clips."""
from __future__ import annotations

import os as _os
_os.environ.setdefault("MIXPEEK_TRAFFIC", "internal")  # Mixpeek's own run: its API calls are internal traffic (minipeek/traffic.py)
import argparse
import datetime as dt
import io
import json
import os
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "matrix"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--api", default=os.environ.get("MIXPEEK_API_URL", "https://api.mixpeek.com"))
    ap.add_argument("--out", default=str(REPO / "docs" / f"video-cloud-stages-{dt.date.today()}.json"))
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    key = os.environ["MIXPEEK_API_KEY"]
    work = Path(a.work)
    os.environ["MINIPEEK_HOME"] = str(work / "home")

    import build as mb
    from lifecycle_proof import held

    from minipeek import integrity, push
    from minipeek.evaluate import _agg, score_query
    from minipeek.mvs_import import load_mvs
    from minipeek.service import Service
    from minipeek.store import Store

    def call(method, path, body=None, ns=None):
        return push._req(a.api, key, ns, method, path, body)

    svc = Service()
    truth = mb.build("newsreel_stories", work / "data")
    hold = [t for t in truth if held(t["query"])]
    samples = sorted((work / "data" / "samples").glob("*.mp4"))
    t = f"video-cloud-{int(time.time())}"
    rec: dict = {"dataset": "newsreel_stories", "namespace": t, "clips": len(samples), "heldout_questions": len(hold)}
    t0 = time.time()
    try:
        push.push_manifest(svc, "round1", a.api, key, target=t, seed=False, carry=True)
        for _ in range(60):  # the namespace answers a few seconds after apply
            try:
                call("GET", "/v1/buckets/videos", ns=t)
                break
            except push.PushError:
                time.sleep(5)
        objects = []
        for f in samples:
            up = call("POST", "/v1/buckets/videos/uploads", {
                "filename": f.name, "content_type": "video/mp4", "file_size_bytes": f.stat().st_size,
                "create_object_on_confirm": True, "blob_property": "video", "blob_type": "video",
                "object_metadata": {"source": f.name, "key": f.name, "title": f.stem.replace("-", " ")}}, ns=t)
            req = urllib.request.Request(up["presigned_url"], data=f.read_bytes(), method="PUT",
                                         headers={"Content-Type": "video/mp4"})
            urllib.request.urlopen(req, timeout=600).read()
            conf = call("POST", f"/v1/buckets/videos/uploads/{up['upload_id']}/confirm", {}, ns=t)
            objects.append(conf.get("object_id"))
        rec["objects"] = len([o for o in objects if o])
        bt = call("POST", "/v1/buckets/videos/batches", {"object_ids": [o for o in objects if o]}, ns=t)
        sub = call("POST", f"/v1/buckets/videos/batches/{bt['batch_id']}/submit", {}, ns=t)
        task = sub.get("task_id") or bt["batch_id"]
        status = "?"
        for _ in range(240):
            st = call("GET", f"/v1/tasks/{task}", ns=t)
            status = str(st.get("status") or "").upper()
            if status in ("COMPLETED", "COMPLETED_WITH_ERRORS", "FAILED", "CANCELLED"):
                break
            time.sleep(10)
        rec["batch_status"], rec["extract_s"] = status, round(time.time() - t0, 1)
        # confirm: the held-out searches on Mixpeek, scored as the local run scores them
        rows = []
        for q in hold:
            r = call("POST", "/v1/retrievers/search/execute", {"inputs": {"query": q["query"]}}, ns=t)
            got = [d.get("source") for d in (r.get("documents") or r.get("results") or [])]
            rows.append({**score_query(got, set(q["expect"]), 10), "ms": 0.0})
        rec["cloud_heldout_ndcg10"] = round(_agg(rows)["ndcg10"], 4) if rows else None
        # integrity, Cloud -> minipeek
        cols = {c["collection_name"]: c["collection_id"] for c in call("POST", "/v1/collections/list", {"limit": 100}, ns=t)
                .get("results") or []}
        cdir = Path(tempfile.mkdtemp(prefix="video-cloud-export-"))
        for name, cid in cols.items():
            e = call("POST", f"/v1/collections/{cid}/export", {"format": "mvs", "include_vectors": True}, ns=t)
            if e.get("download_url"):
                with urllib.request.urlopen(e["download_url"], timeout=600) as fh:
                    tarfile.open(fileobj=io.BytesIO(fh.read())).extractall(cdir / name, filter="data")
        exported = {name: [r for rs in integrity.read_mvs(cdir / name).values() for r in rs] for name in cols
                    if (cdir / name).exists()}
        want = integrity.manifest(exported)
        home = Path(tempfile.mkdtemp(prefix="video-cloud-load-"))
        lsvc = Service(Store(str(home)))
        load_mvs(lsvc, str(cdir), "loaded", names={cid: name for name, cid in cols.items()})
        # every collection the export carried: collections loaded without a manifest are tagged "loaded", which
        # is_system counts as system (they stay out of manifests), and the default digest skips system collections
        got = integrity.of_namespace(lsvc.ns("loaded"), system=True)
        v = integrity.verify(want, got)
        rec["integrity_cloud_to_minipeek"] = {"ok": v["ok"], "documents": v["documents"],
                                              "difference_count": v["difference_count"],
                                              "vectors_per_document": sorted({len(r.get("_vectors") or {}) for rs in exported.values() for r in rs})}
        rec["ok"] = status == "COMPLETED" and rec["cloud_heldout_ndcg10"] is not None and v["ok"] and v["documents"] > 0
    except Exception as e:  # noqa: BLE001 - recorded
        rec["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        rec["ok"] = False
    finally:
        if not a.keep:
            try:
                call("DELETE", f"/v1/namespaces/{t}")
                rec["namespace_deleted"] = True
            except Exception:  # noqa: BLE001
                rec["namespace_deleted"] = False
    rec["seconds"] = round(time.time() - t0, 1)
    rec["date"] = dt.datetime.utcnow().isoformat() + "Z"
    Path(a.out).write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps(rec, default=str))
    return 0 if rec.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
