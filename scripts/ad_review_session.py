"""Record the replay session for an ad-review app: the 41 Mixpeek routes its adapter calls, in the order a person
meets them (set up, intake, inspect, review, library, discover, sources, insight, live), on minipeek, against
examples/ads.manifest.yaml and one short generated video. scripts/replay.py then sends the recording to Mixpeek
Cloud and writes matrix/replay-result.json.

    python scripts/ad_review_session.py --out calls.jsonl --namespace mp-replay-local
    python scripts/replay.py calls.jsonl --namespace-map mp-replay-local=mp-replay-<run> \\
        --key-env MIXPEEK_REPLAY_API_KEY --upload-content calls.mp4 --out matrix/replay-result.json
    python scripts/ad_review_session.py --cleanup-cloud mp-replay-<run> --answers <the replay's --keep-answers>

CI runs all three (.github/workflows/replay.yml).

The session starts no paid call on minipeek. On Cloud it indexes one 4 s video into the manifest's collections.
The sources rows use an S3 connection whose credentials are deliberately invalid, so both hosts store it, test it
and run its sync to a recorded failure without reading anyone's bucket. ROUTES lists the 41 routes; the session
checks it called each of them once at least and exits non-zero otherwise.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ROUTES = [
    ("POST", "/v1/manifest/validate"), ("POST", "/v1/manifest/diff"), ("POST", "/v1/manifest/apply"),
    ("POST", "/v1/manifest/export"), ("POST", "/v1/collections/list"), ("GET", "/v1/collections/{c}"),
    ("POST", "/v1/taxonomies/list"),
    ("POST", "/v1/buckets/{b}/uploads"), ("POST", "/v1/buckets/{b}/uploads/{u}/confirm"),
    ("POST", "/v1/buckets/{b}/objects"), ("POST", "/v1/buckets/{b}/batches"),
    ("POST", "/v1/buckets/{b}/batches/{bt}/submit"), ("GET", "/v1/tasks/{t}"), ("GET", "/v1/batches/{bt}"),
    ("POST", "/v1/buckets/{b}/batches/{bt}/cancel"), ("POST", "/v1/buckets/{b}/batches/{bt}/retry"),
    ("GET", "/v1/collections/{c}/documents/{d}"), ("POST", "/v1/collections/{c}/documents/list"),
    ("GET", "/v1/objects/{o}/decomposition-tree"), ("GET", "/v1/collections/{c}/documents/{d}/lineage"),
    ("GET", "/v1/collections/{c}/documents/{d}/ancestors"), ("GET", "/v1/collections/{c}/documents/{d}/descendants"),
    ("POST", "/v1/annotations"), ("POST", "/v1/annotations/bulk"), ("GET", "/v1/annotations/{a}/versions"),
    ("PATCH", "/v1/collections/{c}/documents/{d}"), ("POST", "/v1/collections/{c}/documents/schema/validate"),
    ("POST", "/v1/collections/{c}/documents/distinct"), ("POST", "/v1/collections/{c}/documents/aggregate"),
    ("POST", "/v1/collections/{c}/documents"),
    ("POST", "/v1/retrievers/{r}/execute"), ("GET", "/v1/retrievers/typeahead"),
    ("POST", "/v1/retrievers/{r}/execute/explain"), ("POST", "/v1/retrievers/executions/list"),
    ("POST", "/v1/organizations/connections"), ("POST", "/v1/organizations/connections/{x}/test"),
    ("POST", "/v1/buckets/{b}/syncs"), ("POST", "/v1/buckets/{b}/syncs/{s}/trigger"), ("GET", "/v1/buckets/{b}/syncs/{s}"),
    ("POST", "/v1/taxonomies/{x}/analytics/transitions"), ("GET", "/v1/events"),
]
#: The fields the search page excludes on, as every ad in this session carries them.
VISIBLE = {"archived": False, "restricted": False, "hidden": False, "media_type": "video"}
#: The search page's filter: three exclusions and one media-type allowlist, in Mixpeek's filter form.
PAGE_FILTER = {"AND": [{"field": "archived", "operator": "ne", "value": True},
                       {"field": "restricted", "operator": "ne", "value": True},
                       {"field": "hidden", "operator": "ne", "value": True},
                       {"field": "media_type", "operator": "in", "value": ["video", "image"]}]}
#: Synthetic library asset ids; the lookup asks for the first three.
LIBRARY = ["lib-0001", "lib-0002", "lib-0003", "lib-0004"]
TERMINAL = {"COMPLETED", "FAILED", "CANCELED", "CANCELLED", "SKIPPED", "completed", "failed"}


def make_video(path: Path) -> Path:
    """A 4 s 320x180 clip with two scenes (red, then blue) and a tone, so scene and time splits both cut it."""
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=red:s=320x180:d=2:r=24",
                    "-f", "lavfi", "-i", "color=c=blue:s=320x180:d=2:r=24",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-map", "2:a",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)], check=True)
    return path


class Session:
    """Calls one host. `send(method, path, json=, data=, files=, params=)` returns (status, answer)."""

    def __init__(self, send, ns: str):
        self.send, self.ns, self.called = send, ns, []

    def __call__(self, method, path, route=None, **kw):
        self.called.append((method, route or path))
        return self.send(method, path, ns=self.ns, **kw)

    def wait(self, path, route, timeout=900):
        t0 = time.time()
        while True:
            st, out = self("GET", path, route)
            s = (out or {}).get("status") if isinstance(out, dict) else None
            if st >= 400 or s in TERMINAL or time.time() - t0 > timeout:
                return out
            time.sleep(2)


def run(s: Session, manifest: str, video: Path) -> None:
    form = {"manifest_file": ("ads.manifest.yaml", manifest, "application/x-yaml")}
    params = {"parameters": '{"namespace": "%s"}' % s.ns}
    s("POST", "/v1/manifest/validate", files=form, data=params)
    s("POST", "/v1/manifest/diff", files=form, data=params)
    _, applied = s("POST", "/v1/manifest/apply", files=form, data=params)
    ns_id = next((r.get("resource_id") for r in (applied or {}).get("resources") or []
                  if r.get("resource_type") == "namespace"), s.ns)
    _, cols = s("POST", "/v1/collections/list", json={})
    by = {c["collection_name"]: c for c in (cols or {}).get("results") or []}
    s("GET", f"/v1/collections/{by['ad_titles']['collection_id']}", "/v1/collections/{c}")
    _, taxes = s("POST", "/v1/taxonomies/list", json={})
    tax = next(t for t in (taxes or {}).get("results") or [] if t.get("taxonomy_name") == "ad_tone")

    # intake: upload the ad, register it, break it down
    bucket = by["ad_titles"]["source"]["bucket_ids"][0]
    _, up = s("POST", f"/v1/buckets/{bucket}/uploads", "/v1/buckets/{b}/uploads",
              json={"filename": "ad-001.mp4", "content_type": "video/mp4", "file_size_bytes": video.stat().st_size,
                    "blob_property": "video", "blob_type": "video", "create_object_on_confirm": True,
                    "object_metadata": {"asset_id": "ad-001", "title": "Half price shoes this week", **VISIBLE}})
    s.send("PUT", up["presigned_url"], ns=s.ns, raw=video.read_bytes(), external=True, content_type="video/mp4")
    _, conf = s("POST", f"/v1/buckets/{bucket}/uploads/{up['upload_id']}/confirm", "/v1/buckets/{b}/uploads/{u}/confirm",
                json={})
    oid = conf["object_id"]
    _, first = s("GET", f"/v1/buckets/{bucket}/objects/{oid}")  # a lookup, outside the 41
    s.called.pop()
    blob = next(x for x in first.get("blobs") or [] if x.get("property") == "video")
    url = (blob.get("properties") or {}).get("url")  # Cloud's blob answers its file at properties.url
    # a second ad registered by reference to the same file; it is not batched, so it costs nothing to index
    s("POST", f"/v1/buckets/{bucket}/objects", "/v1/buckets/{b}/objects",
      json={"key_prefix": "/ads", "asset_id": "ad-002", "title": "A customer on her shoes", **VISIBLE,
            "blobs": [{"property": "video", "type": "video", "data": url}]})
    _, bt = s("POST", f"/v1/buckets/{bucket}/batches", "/v1/buckets/{b}/batches", json={"object_ids": [oid]})
    bid = bt["batch_id"]
    _, sub = s("POST", f"/v1/buckets/{bucket}/batches/{bid}/submit", "/v1/buckets/{b}/batches/{bt}/submit", json={})
    if (sub or {}).get("task_id"):
        s.wait(f"/v1/tasks/{sub['task_id']}", "/v1/tasks/{t}")
    s.wait(f"/v1/batches/{bid}", "/v1/batches/{bt}")
    # a second batch to cancel and retry, so the run's own batch keeps its documents
    _, bt2 = s("POST", f"/v1/buckets/{bucket}/batches", "/v1/buckets/{b}/batches", json={"object_ids": [oid]})
    s("POST", f"/v1/buckets/{bucket}/batches/{bt2['batch_id']}/cancel", "/v1/buckets/{b}/batches/{bt}/cancel", json={})
    # Cloud cancels asynchronously, and a retry before the cancel lands answers 400 "still processing"
    s.wait(f"/v1/batches/{bt2['batch_id']}", "lookup", timeout=120)
    s.called[:] = [c for c in s.called if c[1] != "lookup"]
    s("POST", f"/v1/buckets/{bucket}/batches/{bt2['batch_id']}/retry", "/v1/buckets/{b}/batches/{bt}/retry", json={})

    # inspect
    seg, whole, titles = (by[n]["collection_id"] for n in ("ad_segments", "ad_whole", "ad_titles"))
    D = "/v1/collections/{c}/documents/{d}"
    _, lane = s("POST", f"/v1/collections/{seg}/documents/list", json={
        "filters": {"AND": [{"field": "root_object_id", "operator": "eq", "value": oid}]},
        "sort": {"field": "start_time", "direction": "asc"}})
    s.called.pop()  # finds the pieces the batch just made; the by-id read below is the app's call
    pieces = (lane or {}).get("results") or (lane or {}).get("documents") or []
    piece = pieces[0]["document_id"]
    # scenes by id: the pieces just made, with the fields a timeline shows
    s("POST", f"/v1/collections/{seg}/documents/list", "/v1/collections/{c}/documents/list",
      json={"filters": {"AND": [{"field": "document_id", "operator": "in", "value": [p["document_id"] for p in pieces]}]},
            "limit": 50, "select": ["start_time", "end_time", "asset_id", "thumbnail_url"]})
    _, wl = s("POST", f"/v1/collections/{whole}/documents/list", "/v1/collections/{c}/documents/list", json={})
    ad = ((wl or {}).get("results") or (wl or {}).get("documents") or [{}])[0].get("document_id")
    s("GET", f"/v1/collections/{seg}/documents/{piece}", D)
    s("GET", f"/v1/objects/{oid}/decomposition-tree", "/v1/objects/{o}/decomposition-tree")
    s("GET", f"/v1/collections/{seg}/documents/{piece}/lineage", D + "/lineage")
    s("GET", f"/v1/collections/{seg}/documents/{piece}/ancestors", D + "/ancestors")
    s("GET", f"/v1/collections/{whole}/documents/{ad}/descendants", D + "/descendants")

    # review
    _, ann = s("POST", "/v1/annotations", json={"document_id": piece, "collection_id": seg, "label": "rejected",
                                                "reasoning": "logo cut off"})
    s("POST", "/v1/annotations/bulk", json={"create": [
        {"document_id": p["document_id"], "collection_id": seg, "label": "valid"} for p in pieces[1:3]]})
    s("GET", f"/v1/annotations/{(ann or {}).get('annotation_id')}/versions", "/v1/annotations/{a}/versions")
    s("PATCH", f"/v1/collections/{seg}/documents/{piece}", D, json={"metadata": {"slot": "hook"}})
    s("POST", f"/v1/collections/{titles}/documents/schema/validate", "/v1/collections/{c}/documents/schema/validate",
      json={"asset_id": "ad-001"})

    # library
    s("POST", f"/v1/collections/{titles}/documents/distinct", "/v1/collections/{c}/documents/distinct",
      json={"field": "asset_id"})
    s("POST", f"/v1/collections/{seg}/documents/aggregate", "/v1/collections/{c}/documents/aggregate",
      json={"group_by": [{"field": "asset_id"}], "aggregations": [{"function": "count", "alias": "n"}]})
    s("POST", f"/v1/collections/{titles}/documents", "/v1/collections/{c}/documents",
      json={"metadata": {"asset_id": "shelf-1", "title": "kept for later"}})
    # the library: assets written directly, each with its current version's files, then looked up by id
    lib = by["ad_library"]["collection_id"]
    for aid in LIBRARY:
        s("POST", f"/v1/collections/{lib}/documents", "/v1/collections/{c}/documents", json={"metadata": {
            "id": aid, "title": f"Library asset {aid}",
            "row": {"current_version": {"version": 2, "urls": {
                "poster": f"https://assets.example.com/{aid}/v2/poster.jpg",
                "proxy": f"https://assets.example.com/{aid}/v2/proxy.mp4"}}}}})
    s("POST", f"/v1/collections/{lib}/documents/list", "/v1/collections/{c}/documents/list",
      json={"filters": {"AND": [{"field": "metadata.id", "operator": "in", "value": LIBRARY[:3]}]}, "limit": 10,
            "select": ["metadata.id", "metadata.row.current_version.urls"]})

    # discover
    rets = {r["retriever_name"]: r["retriever_id"] for r in
            (s("POST", "/v1/retrievers/list", json={})[1] or {}).get("results") or []}
    s.called.pop()  # the list above is the session's own lookup, not one of the 41
    # the search page: a ranked search, filtered by the page's exclusions, one cursor page of 30
    s("POST", f"/v1/retrievers/{rets['ranked_search']}/execute", "/v1/retrievers/{r}/execute",
      json={"inputs": {"query": "shoes on sale", "raw_query": "shoes on sale", "gates": [], "page_limit": 30,
                       "page_filter": PAGE_FILTER},
            "pagination": {"method": "cursor", "limit": 30}})
    s("GET", "/v1/retrievers/typeahead", params={"q": "sce"})
    s("POST", f"/v1/retrievers/{rets['scenes_after']}/execute/explain", "/v1/retrievers/{r}/execute/explain",
      json={"inputs": {"after": 0}})
    s("POST", "/v1/retrievers/executions/list", json={})

    # sources: invalid credentials, so nothing is read from anyone's bucket
    _, conn = s("POST", "/v1/organizations/connections", json={
        "name": f"{s.ns}-src", "provider_type": "s3",
        "provider_config": {"provider_type": "s3", "bucket_name": "replay-nowhere", "region": "us-east-1",
                            "credentials": {"type": "access_key", "aws_access_key_id": "AKIAREPLAYNOTAKEY00",
                                            "aws_secret_access_key": "replay-not-a-secret"}}})
    cid = (conn or {}).get("connection_id") or "missing"
    s("POST", f"/v1/organizations/connections/{cid}/test", "/v1/organizations/connections/{x}/test", json={})
    _, sync = s("POST", f"/v1/buckets/{bucket}/syncs", "/v1/buckets/{b}/syncs",
                json={"connection_id": cid, "source_path": "ads/", "sync_mode": "initial_only", "skip_batch_submission": True})
    sid = (sync or {}).get("sync_config_id") or "missing"
    s("POST", f"/v1/buckets/{bucket}/syncs/{sid}/trigger", "/v1/buckets/{b}/syncs/{s}/trigger", json={})
    s("GET", f"/v1/buckets/{bucket}/syncs/{sid}", "/v1/buckets/{b}/syncs/{s}")

    # insight, live, and the Language read back
    s("POST", f"/v1/taxonomies/{tax['taxonomy_id']}/analytics/transitions", "/v1/taxonomies/{x}/analytics/transitions",
      json={"collection_id": titles, "taxonomy_id": tax["taxonomy_id"], "from_step": "offer", "to_step": "story"})
    s("GET", "/v1/events", params={"limit": 20})
    s("POST", "/v1/manifest/export", json={"namespace_ids": [ns_id]})


def missing(called) -> list:
    """The ROUTES the session did not call, comparing by shape (each {param} matches one path segment)."""
    pats = [(m, re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", r) + "$")) for m, r in ROUTES]
    have = set()
    for m, path in called:
        for i, (pm, rx) in enumerate(pats):
            if pm == m and rx.match(re.sub(r"\{[^}]+\}", "x", path)):
                have.add(i)
    return [ROUTES[i] for i in range(len(ROUTES)) if i not in have]


def local_sender(store_dir: Path):
    from fastapi.testclient import TestClient

    from minipeek.server import create_app
    from minipeek.store import Store

    c = TestClient(create_app(Store(store_dir)))

    def send(method, path, ns=None, json=None, data=None, files=None, params=None, raw=None, external=False,
             content_type=None):
        if external:  # the presigned PUT: on minipeek the URL is this server's own
            path = re.sub(r"^https?://[^/]+", "", path)
            r = c.request(method, path, content=raw, headers={"X-Namespace": ns,
                                                              **({"Content-Type": content_type} if content_type else {})})
        else:
            r = c.request(method, path, json=json, data=data, files=files, params=params,
                          headers={"X-Namespace": ns} if ns else {})
        try:
            return r.status_code, r.json() if r.content else None
        except ValueError:
            return r.status_code, None
    return send


def cleanup_cloud(ns: str, answers: Path, api: str, key: str) -> int:
    """Delete what the replay made on Cloud: the namespace (and everything in it) and the session's connection,
    found in the replayed answers. Each delete is reported; a failure exits non-zero."""
    import json
    import urllib.error
    import urllib.request

    def call(method, path):
        req = urllib.request.Request(api.rstrip("/") + path, method=method)
        req.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, ""
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(errors="replace")[:400]
    conns = []
    if answers.exists():
        for line in answers.read_text().splitlines():
            a = json.loads(line)
            if a["path"] == "/v1/organizations/connections" and isinstance(a.get("response"), dict):
                conns.append(a["response"].get("connection_id"))
    bad = 0
    # force=true cancels this namespace's unfinished batches first; the name guard in main() keeps it to mp-replay-*
    for path in [f"/v1/organizations/connections/{c}" for c in conns if c] + [f"/v1/namespaces/{ns}?force=true"]:
        st, why = call("DELETE", path)
        print("DELETE", path, st, why)
        bad += st >= 400 and st != 404
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cleanup-cloud", metavar="NAMESPACE", help="delete what a replay made on Cloud, and exit")
    ap.add_argument("--answers", default="out/cloud-answers.jsonl", help="the replay's --keep-answers file")
    ap.add_argument("--api", default="https://api.mixpeek.com")
    ap.add_argument("--key-env", default="MIXPEEK_REPLAY_API_KEY")
    ap.add_argument("--out", default="calls.jsonl")
    ap.add_argument("--namespace", default="mp-replay-local")
    ap.add_argument("--video", help="the ad to upload (default: a generated 4 s clip, kept beside --out)")
    ap.add_argument("--store", help="minipeek store directory (default: a new temporary one)")
    a = ap.parse_args(argv)
    if a.cleanup_cloud:
        if not a.cleanup_cloud.startswith("mp-replay-"):
            print("refusing: the replay only deletes namespaces it named mp-replay-*", file=sys.stderr)
            return 2
        return cleanup_cloud(a.cleanup_cloud, Path(a.answers), a.api, os.environ.get(a.key_env) or "")
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    video = Path(a.video) if a.video else make_video(out.with_suffix(".mp4"))
    os.environ["MINIPEEK_RECORD_CALLS"] = str(out)
    store = Path(a.store) if a.store else Path(tempfile.mkdtemp(prefix="replay-store-"))
    s = Session(local_sender(store), a.namespace)
    run(s, (ROOT / "examples" / "ads.manifest.yaml").read_text(), video)
    gone = missing(s.called)
    print(f"recorded {len(out.read_text().splitlines())} calls to {out}; video {video}")
    if gone:
        print("routes not called:", gone, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
