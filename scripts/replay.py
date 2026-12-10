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
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

VOLATILE_SUFFIX = ("_at", "_time", "_ms", "_seconds", "_sec_wall")
VOLATILE = {"took", "latency", "elapsed", "duration_ms", "processing_time_ms", "timestamp", "request_id", "trace_id"}


def _is_id_key(k: str) -> bool:
    return k == "id" or k.endswith("_id")


def learn(rec: Any, got: Any, ids: dict[str, str]) -> None:
    """Pair the recorded answer with the replayed one and map each id the two hosts minted differently."""
    if isinstance(rec, dict) and isinstance(got, dict):
        for k, v in rec.items():
            if k not in got:
                continue
            if _is_id_key(k) and isinstance(v, str) and isinstance(got[k], str) and v != got[k] and v:
                ids.setdefault(v, got[k])
            else:
                learn(v, got[k], ids)
    elif isinstance(rec, list) and isinstance(got, list):
        for a, b in zip(rec, got):
            learn(a, b, ids)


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
        return {k: normal(v) for k, v in sorted(x.items())
                if k not in VOLATILE and not k.endswith(VOLATILE_SUFFIX)}
    if isinstance(x, list):
        return [normal(v) for v in x]
    if isinstance(x, float):
        return round(x, 4)
    return x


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


def http_sender(api: str, key: str | None) -> Sender:
    def send(method: str, path: str, query: str, namespace: str | None, body: Any):
        url = api.rstrip("/") + path + (f"?{query}" if query else "")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if key:
            req.add_header("Authorization", f"Bearer {key}")
        if namespace:
            req.add_header("X-Namespace", namespace)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                raw, code = r.read(), r.status
        except urllib.error.HTTPError as e:
            raw, code = e.read(), e.code
        try:
            return code, json.loads(raw) if raw.strip() else None
        except ValueError:
            return code, None
    return send


def replay(calls: list[dict], send: Sender, ns_map: dict[str, str] | None = None, keep: list | None = None) -> dict:
    ids: dict[str, str] = dict(ns_map or {})
    equal, mismatches, skipped = 0, [], 0
    for i, c in enumerate(calls):
        if c.get("body_type"):  # a multipart upload: its file bytes were not recorded
            skipped += 1
            continue
        ns = c.get("namespace")
        status, got = send(c["method"], rewrite(c["path"], ids), rewrite(c.get("query") or "", ids),
                           rewrite(ns, ids) if ns else None, rewrite(c.get("body"), ids))
        learn(c.get("response"), got, ids)
        if keep is not None:  # --keep-answers: the replayed host's answers, to see its values
            keep.append({"call": i, "method": c["method"], "path": c["path"], "status": status, "response": got})
        want = normal(rewrite(c.get("response"), ids))
        diff = None if status == c.get("status") else f"status {c.get('status')} vs {status}"
        diff = diff or first_diff(want, normal(got))
        if diff is None:
            equal += 1
        elif len(mismatches) < 50:
            mismatches.append({"call": i, "method": c["method"], "path": c["path"], "diff": diff,
                               "diffs": all_diffs(want, normal(got)) if status == c.get("status") else [diff]})
    return {"calls": len(calls) - skipped, "equal": equal, "skipped_uploads": skipped, "mismatches": mismatches}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("recording")
    ap.add_argument("--api", default="https://api.mixpeek.com")
    ap.add_argument("--key-env", default="MIXPEEK_API_KEY", help="the environment variable holding the key")
    ap.add_argument("--namespace-map", action="append", default=[], metavar="RECORDED=REPLAYED")
    ap.add_argument("--out", default="matrix/replay-result.json")
    ap.add_argument("--keep-answers", metavar="FILE", help="also write the replayed host's answers (JSONL)")
    a = ap.parse_args(argv)
    calls = [json.loads(x) for x in Path(a.recording).read_text().splitlines() if x.strip()]
    ns_map = dict(m.split("=", 1) for m in a.namespace_map)
    kept: list | None = [] if a.keep_answers else None
    res = replay(calls, http_sender(a.api, os.environ.get(a.key_env)), ns_map, kept)
    if kept is not None:
        Path(a.keep_answers).write_text("".join(json.dumps(k) + "\n" for k in kept))
    res = {**res, "host": a.api, "recording": Path(a.recording).name}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"{res['equal']} of {res['calls']} answers equal ({res['skipped_uploads']} uploads skipped) -> {a.out}")
    return 0 if res["calls"] and res["equal"] == res["calls"] else 1


if __name__ == "__main__":
    sys.exit(main())
