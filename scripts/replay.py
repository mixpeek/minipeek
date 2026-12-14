"""Replay calls recorded on minipeek (MINIPEEK_RECORD_CALLS=calls.jsonl) against another host, Mixpeek Cloud by
default, and count the answers that are equal. Writes {calls, equal, mismatches} (matrix/replay-result.json).

    python scripts/replay.py calls.jsonl --api https://api.mixpeek.com --key-env MIXPEEK_API_KEY \\
        --namespace-map app=app_replay --out matrix/replay-result.json

Each host mints its own ids, so ids are learned as the replay goes: where the recorded answer and the replayed
answer hold different strings under the same *_id / id key, the recorded one maps to the replayed one, and every
later path, query and body is rewritten with that map before it is sent. Two answers are equal when their status
is equal and their JSON is equal after the map, with times and durations (keys ending _at, _time, _ms, _seconds,
took, latency) left out and numbers compared to 4 decimal places. The key is read from the environment variable
named by --key-env when the replay starts, and is never printed or written.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

VOLATILE_SUFFIX = ("_at", "_ms", "_seconds", "_sec_wall")
# measured timings named *_time; a document's start_time and end_time are content and stay compared
TIMING = {"processing_time", "execution_time", "response_time", "query_time", "total_time", "elapsed_time", "wall_time",
          "time", "latency_time", "search_time", "fetch_time"}
VOLATILE = {"took", "latency", "elapsed", "duration_ms", "processing_time_ms", "timestamp", "request_id", "trace_id",
            "bottleneck_stages",  # explain names the slowest stage by measured time, which varies run to run
            # each host's own identity and storage: who called (a key, or minipeek), where it keeps a file, and the
            # host-specific hints (a curl line or a Studio link naming that host)
            "actor_id", "actor_type", "s3_key", "presigned_url", "curl", "studio_url", "internal_id",
            # the change feed's position: each host numbers its own feed (an org's seq on Mixpeek, a process's here)
            # and its cursors are opaque tokens over that number
            "seq", "cursor", "next_cursor"}


def _is_id_key(k: str) -> bool:
    """Values each host mints for itself: ids, where it stores a file (a URL or path), a hash over ids, and an
    object's content_hash, which hashes where the host stored the file when the request carried no bytes."""
    return k in ("id", "url", "data", "config_hash", "content_hash") or k.endswith(("_id", "_url"))


MINTED = re.compile(r"^([a-z]+_)+[0-9a-f]{6,}$|^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$|^mvs_bucket_")


def _minted(v: Any, w: Any, key: str = "") -> bool:
    """Two values a host minted for the same thing. Under an id key both must look minted (a prefix and hex, or a
    UUID), so a name such as feature_extractor_id's multimodal_extractor_v1 is compared, never mapped."""
    if not (isinstance(v, str) and isinstance(w, str) and v != w and v):
        return False
    if key == "id" or key.endswith("_id"):
        return bool(MINTED.match(v) and MINTED.match(w))
    return True


def learn(rec: Any, got: Any, ids: dict[str, str]) -> None:
    """Pair the recorded answer with the replayed one and map each id the two hosts minted differently."""
    if isinstance(rec, dict) and isinstance(got, dict):
        for k, v in rec.items():
            if k not in got:
                continue
            if _is_id_key(k) and _minted(v, got[k], k):
                ids.setdefault(v, got[k])
            elif k.endswith("_ids") and isinstance(v, list) and isinstance(got[k], list):
                for x, y in zip(v, got[k]):
                    if _minted(x, y):
                        ids.setdefault(x, y)
            else:
                learn(v, got[k], ids)
    elif isinstance(rec, list) and isinstance(got, list):
        for a, b in pair(rec, got, ids):
            learn(a, b, ids)


NAME_KEYS = ("collection_name", "bucket_name", "retriever_name", "taxonomy_name", "cluster_name", "namespace_name",
             "name", "label", "stage_name")


def _name(x: Any) -> tuple | None:
    if not isinstance(x, dict):
        return None
    k = next((k for k in NAME_KEYS if isinstance(x.get(k), str)), None)
    return (k, x[k], x.get("resource_type")) if k else None


def pair(rec: list, got: list, ids: dict | None = None) -> list[tuple]:
    """The items of two lists that are the same thing. An item that carries a name (collection_name, name, ...)
    pairs with the item of the same name, after the ids learned so far are applied to the name, since hosts list in
    different orders and one may hold resources the other lacks. Items left over pair by position."""
    by: dict = {}
    for y in got:
        n = _name(y)
        if n is not None:
            by.setdefault(n, y)
    out, left_rec, used = [], [], set()
    for x in rec:
        n = _name(x)
        n = (n[0], rewrite(n[1], ids or {}), n[2]) if n else None
        if n is not None and n in by and id(by[n]) not in used:
            out.append((x, by[n]))
            used.add(id(by[n]))
        else:
            left_rec.append(x)
    left_got = [y for y in got if id(y) not in used]
    sig_r, sig_g = [_signature(x) for x in left_rec], [_signature(y) for y in left_got]
    if left_rec and len(set(sig_r)) == len(sig_r) == len(sig_g) and set(sig_r) == set(sig_g):
        # unnamed rows (documents) each host returned in its own order: paired by their content, ids left out
        by_sig = dict(zip(sig_g, left_got))
        return out + [(x, by_sig[k]) for x, k in zip(left_rec, sig_r)]
    if left_rec and len(left_rec) == len(left_got) and all(isinstance(x, dict) for x in left_rec + left_got):
        # contents differ a little between hosts (a duration's precision): each row pairs with the other host's row
        # it shares the most values with, when that choice is unambiguous
        leaves_g = [_leaves(y) for y in left_got]
        pairs, taken = [], set()
        for x in left_rec:
            lx = _leaves(x)
            scores = [(len(lx & lg), j) for j, lg in enumerate(leaves_g) if j not in taken]
            scores.sort(reverse=True)
            if not scores or (len(scores) > 1 and scores[0][0] == scores[1][0]):
                return out + list(zip(left_rec, left_got))
            taken.add(scores[0][1])
            pairs.append((x, left_got[scores[0][1]]))
        return out + pairs
    return out + list(zip(left_rec, left_got))


def _leaves(x: Any) -> set:
    """An item's (path, value) pairs, ids, URLs, hashes and timestamps left out."""
    out: set = set()

    def walk(v, path):
        if isinstance(v, dict):
            for k, w in v.items():
                if not (_is_id_key(k) or k.endswith(("_ids", "_hash", "_at")) or k in VOLATILE or k.startswith("_")):
                    walk(w, f"{path}.{k}")
        elif isinstance(v, list):
            for i, w in enumerate(v):
                walk(w, f"{path}[{i}]")
        else:
            out.add((path, round(v, 3) if isinstance(v, float) else v if isinstance(v, (str, int, bool, type(None))) else str(v)))
    walk(x, "")
    return out


def _signature(x: Any) -> str:
    """An item's content without what each host mints for itself (ids, URLs, hashes) or times: two hosts' answers
    for the same document share it."""
    def strip(v):
        if isinstance(v, dict):
            return {k: strip(w) for k, w in v.items() if not _is_id_key(k) and not k.endswith(("_ids", "_hash"))
                    and k not in VOLATILE and not k.endswith("_at") and not k.startswith("_")}  # start_time is content
        if isinstance(v, list):
            return [strip(w) for w in v]
        return round(v, 3) if isinstance(v, float) else v
    return json.dumps(strip(x), sort_keys=True, default=str)


def rewrite(x: Any, ids: dict[str, str]) -> Any:
    if isinstance(x, str):
        if x in ids:
            return ids[x]
        for a in sorted(ids, key=len, reverse=True):  # an id inside a path or a filter string
            if len(a) >= 8 and a in x:
                x = x.replace(a, ids[a])
        return x
    if isinstance(x, dict):
        return {rewrite(k, ids) if isinstance(k, str) else k: rewrite(v, ids) for k, v in x.items()}
    if isinstance(x, list):
        return [rewrite(v, ids) for v in x]
    return x


def normal(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: (_uncommented(v) if k == "manifest" and isinstance(v, str) else normal(v)) for k, v in sorted(x.items())
                if k not in VOLATILE and k not in TIMING and not k.endswith(VOLATILE_SUFFIX)}
    if isinstance(x, list):
        out = [normal(v) for v in x]
        names = [_name(v) for v in x]
        if out and all(n is not None for n in names) and len(set(names)) == len(names):
            # a list of named items (collections, retrievers) in each host's own order: compared by name
            out = [o for _, o in sorted(zip(names, out), key=lambda t: tuple(str(p) for p in t[0]))]
        return out
    if isinstance(x, float):
        return round(x, 4)
    return x


def _uncommented(text: str) -> str:
    """An exported manifest without its comment lines: the header names who exported it, which differs per host."""
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def _open_keys_dropped(want: Any, got: Any, schema: Any) -> tuple[Any, Any]:
    """Both answers without the keys only one of them has where the route's response model allows keys it does not
    name (additionalProperties not false): the spec permits them, so they are not a difference. A key the model
    declares and one side omits still counts."""
    try:
        from minipeek import fill
    except ImportError:
        return want, got
    if schema is None:
        return want, got
    s = fill._branch(want, schema)
    if isinstance(want, dict) and isinstance(got, dict):
        props = s.get("properties") or {}
        closed = s.get("additionalProperties") is False
        w, g = dict(want), dict(got)
        for k in set(w) ^ set(g):
            if k not in props and not closed:
                w.pop(k, None)
                g.pop(k, None)
        for k in set(w) & set(g):
            sub = props.get(k) if k in props else (s.get("additionalProperties") if isinstance(s.get("additionalProperties"), dict) else {})
            w[k], g[k] = _open_keys_dropped(w[k], g[k], fill._resolve(sub) if sub else {})
        return w, g
    if isinstance(want, list) and isinstance(got, list) and s.get("items"):
        pairs = [_open_keys_dropped(a, b, fill._resolve(s["items"])) for a, b in zip(want, got)]
        return [p[0] for p in pairs] + want[len(pairs):], [p[1] for p in pairs] + got[len(pairs):]
    return want, got


def _model(method: str, path: str):
    try:
        from minipeek import fill
    except ImportError:
        return None
    for key in fill.models()["routes"]:
        m, t = key.split(" ", 1)
        if m == method.upper() and re.fullmatch(re.sub(r"\\\{\\\}", "[^/]+", re.escape(t)), path):
            return fill._resolve(fill.models()["routes"][key])
    return None


# The recording's stand-in embedder: CI records minipeek with MINIPEEK_EMBEDDINGS=hash, so the model a document or a
# vector index names is "hash" there and the real model on Mixpeek. Only the values that name the model or its output
# size are set aside, and only where the recording names the stand-in; everything the model's output feeds (counts,
# durations, fps, scores) is still compared. Each set-aside value is counted in the result as stand_in_values.
STAND_IN = "hash"
MODEL_KEYS = ("model", "inference_name", "inference_service_id")


def stand_in(want: Any, got: Any) -> int:
    """Set aside, in place, the model identity both sides name where the recording names the stand-in embedder: the
    keys in MODEL_KEYS whose recorded value is "hash", and a vector index's dimensions beside such a key. Returns
    how many values were set aside."""
    n = 0
    if isinstance(want, dict) and isinstance(got, dict):
        named = [k for k in MODEL_KEYS if want.get(k) == STAND_IN and k in got]
        for k in named:
            want[k] = got[k] = "<model>"
            n += 1
        if named and "dimensions" in want and "dimensions" in got:
            want["dimensions"] = got["dimensions"] = "<model>"
            n += 1
        for k in set(want) & set(got):
            n += stand_in(want[k], got[k])
    elif isinstance(want, list) and isinstance(got, list):
        for a, b in zip(want, got):
            n += stand_in(a, b)
    return n


def first_diff(a: Any, b: Any, path: str = "$") -> str | None:
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}: only on {'the recording' if k in a else 'the replay'}"
            d = first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} items vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {json.dumps(a)[:80]} vs {json.dumps(b)[:80]}"


def all_diffs(a: Any, b: Any, path: str = "$", out: list | None = None, cap: int = 40) -> list[str]:
    """Every difference, not only the first, up to cap: what a gap list for one call is built from."""
    out = [] if out is None else out
    if len(out) >= cap:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: only on {'the recording' if k in a else 'the replay'}")
            else:
                all_diffs(a[k], b[k], f"{path}.{k}", out, cap)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            all_diffs(x, y, f"{path}[{i}]", out, cap)
    else:
        d = first_diff(a, b, path)
        if d:
            out.append(d)
    return out


Sender = Callable[[str, str, str, "str | None", Any], "tuple[int, Any]"]


def _multipart(form: dict) -> tuple[bytes, str]:
    import secrets

    edge = "replay" + secrets.token_hex(12)
    parts = []
    for name, f in form.items():
        disp = f'form-data; name="{name}"' + (f'; filename="{f["filename"]}"' if f.get("filename") else "")
        head = f"--{edge}\r\nContent-Disposition: {disp}\r\n"
        if f.get("filename"):
            head += f"Content-Type: {f.get('content_type') or 'application/octet-stream'}\r\n"
        parts.append(head.encode() + b"\r\n" + f["text"].encode() + b"\r\n")
    return b"".join(parts) + f"--{edge}--\r\n".encode(), f"multipart/form-data; boundary={edge}"


def http_sender(api: str, key: str | None) -> Sender:
    def send(method: str, path: str, query: str, namespace: str | None, body: Any, form: dict | None = None,
             raw: bytes | None = None, content_type: str | None = None):
        external = path.startswith("http")  # a presigned PUT: no key, no namespace, the bytes as they are
        url = path if external else api.rstrip("/") + path + (f"?{query}" if query else "")
        ctype = "application/json"
        if raw is not None:
            data, ctype = raw, content_type or "application/octet-stream"
        elif form:
            data, ctype = _multipart(form)
        else:
            data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Content-Type", ctype)  # a presigned URL may sign it: the upload's own type
        if not external:  # Mixpeek's own run: counted as internal, not a customer's (minipeek.traffic)
            for k, v in _traffic_headers().items():
                req.add_header(k, v)
        if key and not external:
            req.add_header("Authorization", f"Bearer {key}")
        if namespace and not external:
            req.add_header("X-Namespace", namespace)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                got, code = r.read(), r.status
        except urllib.error.HTTPError as e:
            got, code = e.read(), e.code
        try:
            return code, json.loads(got) if got.strip() else None
        except ValueError:
            return code, None
    return send


def _traffic_headers() -> dict:
    try:
        from minipeek.traffic import mixpeek_headers
    except ImportError:
        return {}
    return mixpeek_headers()


POLLED = ("/v1/tasks/", "/v1/batches/")
CONFIRM = re.compile(r"^/v1/buckets/[^/]+/uploads/([^/]+)/confirm$")


def collapse_polls(calls: list[dict]) -> list[dict]:
    """A run of GETs on one task or batch is a poll: keep its last call, which the replay repeats until the other
    host reaches the same status."""
    out: list[dict] = []
    for c in calls:
        if out and c["method"] == "GET" and out[-1]["method"] == "GET" and c["path"] == out[-1]["path"] \
                and c["path"].startswith(POLLED):
            out[-1] = {**c, "poll": True}
        else:
            out.append({**c, "poll": c["method"] == "GET" and c["path"].startswith(POLLED)})
    return out


def replay(calls: list[dict], send: Sender, ns_map: dict[str, str] | None = None, keep: list | None = None,
           upload: bytes | None = None, poll_timeout: float = 1200, sleep: Callable[[float], None] = time.sleep,
           key_blocked: list[str] | None = None) -> dict:
    """Send each recorded call to the other host and compare. A multipart call is sent again from its recorded text
    fields; one with binary parts is skipped. Before an upload's confirm, `upload` is PUT to the presigned URL the
    other host answered for that upload."""
    ids: dict[str, str] = dict(ns_map or {})
    presigned: dict[str, tuple] = {}
    puts: list[dict] = []  # each presigned PUT's status: a failed one explains the confirm after it
    equal, mismatches, skipped, set_aside = 0, [], 0, 0
    calls = collapse_polls(calls)
    blocked_rx = [re.compile(x) for x in key_blocked or []]
    blocked: list[dict] = []  # calls the replaying key may not make: not sent, not counted, listed
    for i, c in enumerate(calls):
        if c.get("body_type") and not c.get("form"):  # binary multipart: its file bytes were not recorded
            skipped += 1
            continue
        if any(rx.search(c["path"]) for rx in blocked_rx):
            blocked.append({"call": i, "method": c["method"], "path": c["path"]})
            continue
        ns = c.get("namespace")
        path = rewrite(c["path"], ids)
        m = CONFIRM.match(path)
        if m and upload is not None and presigned.get(m.group(1)):
            url, ctype = presigned[m.group(1)]
            put_status, _ = send("PUT", url, "", None, None, raw=upload, content_type=ctype)
            puts.append({"upload_id": m.group(1), "status": put_status})
        args = (c["method"], path, rewrite(c.get("query") or "", ids), rewrite(ns, ids) if ns else None,
                rewrite(c.get("body"), ids))
        kw = {"form": rewrite(c["form"], ids)} if c.get("form") else {}
        t0 = time.time()
        while True:
            status, got = send(*args, **kw)
            want_status = (c.get("response") or {}).get("status") if isinstance(c.get("response"), dict) else None
            have = got.get("status") if isinstance(got, dict) else None
            if not c.get("poll") or status >= 400 or have == want_status or time.time() - t0 > poll_timeout:
                break
            sleep(5)
        learn(c.get("response"), got, ids)
        if isinstance(got, dict) and got.get("presigned_url") and got.get("upload_id"):
            presigned[got["upload_id"]] = (got["presigned_url"], got.get("content_type"))
        if keep is not None:  # --keep-answers: the replayed host's answers, to see its values
            keep.append({"call": i, "method": c["method"], "path": c["path"], "status": status, "response": got})
        want, got_n = normal(rewrite(c.get("response"), ids)), normal(got)
        if c["path"].endswith("/documents/list") and not (c.get("body") or {}).get("sort") \
                and isinstance(want, dict) and isinstance(got_n, dict):
            # a list with no sort has no defined order on either host: its rows compare as a set
            for side in (want, got_n):
                if isinstance(side.get("results"), list):
                    side["results"] = sorted(side["results"], key=_signature)
        for side in (want, got_n):
            # a batch's tiers are sorted by collection id, and ids are minted on each host: a tier compares as a set
            if isinstance(side, dict) and isinstance(side.get("dag_tiers"), list):
                side["dag_tiers"] = [sorted(t) if isinstance(t, list) else t for t in side["dag_tiers"]]
                for t in side.get("tier_tasks") or []:
                    if isinstance(t, dict) and isinstance(t.get("collection_ids"), list):
                        t["collection_ids"] = sorted(t["collection_ids"])
        if status == c.get("status") and status < 300:
            want, got_n = _open_keys_dropped(want, got_n, _model(c["method"], c["path"]))
        set_aside += stand_in(want, got_n) if status == c.get("status") else 0
        diff = None if status == c.get("status") else f"status {c.get('status')} vs {status}"
        diff = diff or first_diff(want, got_n)
        if diff is None:
            equal += 1
        elif len(mismatches) < 60:
            mismatches.append({"call": i, "method": c["method"], "path": c["path"], "diff": diff,
                               "diffs": all_diffs(want, got_n) if status == c.get("status") else
                               [diff, json.dumps(got)[:300]]})
    return {"calls": len(calls) - skipped - len(blocked), "equal": equal, "skipped_uploads": skipped,
            "key_blocked": blocked, "uploads": puts, "stand_in_values": set_aside, "mismatches": mismatches}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recording")
    ap.add_argument("--api", default="https://api.mixpeek.com")
    ap.add_argument("--key-env", default="MIXPEEK_API_KEY", help="the environment variable holding the key")
    ap.add_argument("--namespace-map", action="append", default=[], metavar="RECORDED=REPLAYED")
    ap.add_argument("--out", default="matrix/replay-result.json")
    ap.add_argument("--keep-answers", metavar="FILE", help="also write the replayed host's answers (JSONL)")
    ap.add_argument("--upload-content", metavar="FILE", help="the file to PUT to each presigned upload URL")
    ap.add_argument("--key-blocked", action="append", default=[], metavar="REGEX",
                    help="a path the replaying key may not call: not sent, not counted, listed under key_blocked")
    a = ap.parse_args(argv)
    calls = [json.loads(x) for x in Path(a.recording).read_text().splitlines() if x.strip()]
    ns_map = dict(m.split("=", 1) for m in a.namespace_map)
    kept: list | None = [] if a.keep_answers else None
    up = Path(a.upload_content).read_bytes() if a.upload_content else None
    res = replay(calls, http_sender(a.api, os.environ.get(a.key_env)), ns_map, kept, upload=up, key_blocked=a.key_blocked)
    if kept is not None:
        Path(a.keep_answers).write_text("".join(json.dumps(k) + "\n" for k in kept))
    res = {**res, "host": a.api, "recording": Path(a.recording).name}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"{res['equal']} of {res['calls']} answers equal ({res['skipped_uploads']} uploads skipped, "
          f"{len(res['key_blocked'])} key-blocked) -> {a.out}")
    return 0 if res["calls"] and res["equal"] == res["calls"] else 1


if __name__ == "__main__":
    sys.exit(main())
