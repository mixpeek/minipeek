"""`minipeek push`, end to end: a namespace that works here, running on Mixpeek, in one command an agent can rerun.

The steps, in order, each one safe to repeat:

1. **check**: the manifest against what Mixpeek runs, before anything is sent. Each gap names the resource, what
   Mixpeek does with it, and what to change (`gaps`).
2. **key**: MIXPEEK_API_KEY, else the key saved for this API in `<home>/cloud.json` (mode 600, as connections.json
   keeps credentials). With neither, `--email` and `--accept-terms` sign up (POST /v1/signup/agent, source
   "minipeek") and save the key. A rerun reuses it: an email has one pending signup at a time.
3. **quote**: POST /v1/organizations/billing/estimate with the manifest and this namespace's object counts.
   `--max-usd` refuses a push whose indexing quote is above it.
4. **activate**: POST /v1/manifest/validate. A new signup's key answers 403 agent_signup_not_active until its person
   saves a card and confirms the email; push names those two things and, with `--wait`, retries until they are done.
5. **apply**, then **documents** with `--documents`: POST /v1/manifest/apply (create_missing), then the documents with
   their vectors (push.push_documents).
6. **verify**: the same query on a retriever here and on Mixpeek, top results compared by the bucket's unique key.
7. **report**: what exists on Mixpeek and how to reach it.

No key is ever printed or returned: every message from Mixpeek is scrubbed of `mxp_sk_` strings first.
"""

from __future__ import annotations

from . import defaults

import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

DONE, ERROR, REFUSED, WAITING, NEEDS_KEY = 0, 1, 2, 3, 4  # exit codes
TEXT_DEFAULT = defaults.get("outputs.text")  # the one text vector Mixpeek's batch path writes
_KEY = re.compile(r"mxp_sk_[A-Za-z0-9_\-]+")


def scrub(x: Any) -> Any:
    """x with every API key replaced, however deep it sits."""
    if isinstance(x, str):
        return _KEY.sub("mxp_sk_<hidden>", x)
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items() if k != "api_key"}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    return x


# ---------------------------------------------------------------- the key, stored as minipeek stores credentials


def _creds_path(root: Path) -> Path:
    return Path(root) / "cloud.json"


def _load(root: Path) -> dict:
    p = _creds_path(root)
    return json.loads(p.read_text()) if p.exists() else {}


def _save(root: Path, rows: dict) -> None:
    p = _creds_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1))
    os.chmod(tmp, 0o600)  # an API key lives here
    os.replace(tmp, p)


def _api_id(api: str) -> str:
    return api.rstrip("/")


def resolve_key(root: Path, api: str) -> tuple[str | None, str | None]:
    """(key, where it came from): the environment first, then the key saved for this API."""
    if os.environ.get("MIXPEEK_API_KEY"):
        return os.environ["MIXPEEK_API_KEY"], "env"
    rec = _load(root).get(_api_id(api)) or {}
    return (rec.get("api_key"), "saved") if rec.get("api_key") else (None, None)


def saved(root: Path, api: str) -> dict:
    """The saved signup for this API, without its key."""
    return {k: v for k, v in (_load(root).get(_api_id(api)) or {}).items() if k != "api_key"}


def _remember(root: Path, api: str, **fields) -> None:
    rows = _load(root)
    rows[_api_id(api)] = {**(rows.get(_api_id(api)) or {}), **fields}
    _save(root, rows)


# ---------------------------------------------------------------- HTTP that never raises on a status


def _http(api: str, method: str, path: str, key: str | None = None, body: Any = None, raw: bytes | None = None,
          ctype: str = "application/json", ns: str | None = None, query: str = "", timeout: float = 600) -> tuple[int, Any]:
    from .traffic import mixpeek_headers

    headers = mixpeek_headers({"Content-Type": ctype})
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if ns:
        headers["X-Namespace"] = ns
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(api.rstrip("/") + path + query, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            code, txt = r.status, r.read()
    except urllib.error.HTTPError as e:
        code, txt = e.code, e.read()
    except urllib.error.URLError as e:
        return 0, {"error": {"message": f"could not reach {api}: {e.reason}"}}
    try:
        return code, json.loads(txt) if txt else {}
    except json.JSONDecodeError:
        return code, txt.decode(errors="replace")


def _err(body: Any) -> dict:
    e = body.get("error") if isinstance(body, dict) else None
    return e if isinstance(e, dict) else {"message": str(body)[:500]}


def inactive(code: int, body: Any) -> dict | None:
    """The activation details when the key belongs to a signup that is not done yet."""
    if code != 403:
        return None
    d = _err(body).get("details") or {}
    return d if (d.get("error_code") or d.get("reason")) == "agent_signup_not_active" else None


def person_steps(details: dict, email: str | None) -> list[str]:
    """What the person must do, one line each, in Mixpeek's order. Nothing else is theirs."""
    missing = details.get("missing") or ["card_on_file", "email_confirmed"]
    out = []
    if "card_on_file" in missing:
        out.append(f"Save a card at {details.get('card_setup_url') or 'the card_setup_url from signup'} "
                   "(a Stripe setup page: nothing is charged).")
    if "email_confirmed" in missing:
        out.append(f"Open the email Mixpeek sent to {email or 'you'} and press Confirm.")
    return out


# ---------------------------------------------------------------- 1. what Mixpeek runs differently


def _contract() -> dict:
    return json.loads((Path(__file__).parent / "contract" / "embeddings.json").read_text()).get("outputs") or {}


def gaps(manifest: dict, documents: bool) -> list[dict]:
    """Each part of the manifest Mixpeek will refuse or run differently: {where, what, fix, blocking}.

    blocking means the push would leave something that does not work on Mixpeek (a collection that never fills, a
    retriever that answers nothing); the others change behaviour and are reported. Mixpeek's own validate runs after
    this and catches what it knows; these are the gaps it accepts and fails on later."""
    out: list[dict] = []
    models = _contract()

    def add(where, what, fix, blocking=True):
        out.append({"where": where, "what": what, "fix": fix, "blocking": blocking})

    for c in manifest.get("collections") or []:
        fe = c.get("feature_extractor") or {}
        name, params = fe.get("feature_extractor_name"), fe.get("parameters") or {}
        where = f"collection {c.get('name')}"
        model = params.get("embedding_model")
        if name == "text_extractor" and model and model != TEXT_DEFAULT:
            m = models.get(model) or {}
            if m.get("cloud_batch_extract") is False and not documents:
                add(where, f"Mixpeek's batch path embeds text with {TEXT_DEFAULT} only, so a collection on {model} is created "
                    "and never filled: its batch fails", f"push with --documents (your {model} vectors are carried), "
                    f"or set embedding_model: {TEXT_DEFAULT}")
        if name == "image_extractor" and (params.get("regions") or params.get("watermark")):
            add(where, "Mixpeek's image_extractor has no overlapping regions or watermark decode",
                "drop parameters.regions and parameters.watermark, or use tile_grid for regions", blocking=False)
    for x in manifest.get("extractors") or []:
        hf = ((x.get("source") or {}).get("huggingface")) or {}
        extra = sorted(set(hf) & {"task", "max_tokens", "prompt"})
        if extra:
            add(f"extractor {x.get('name')}", f"Mixpeek refuses source.huggingface fields {', '.join(extra)}",
                "remove them (Mixpeek accepts repo, revision, framework, token_secret)")
    for r in manifest.get("retrievers") or []:
        for st in r.get("stages") or []:
            where = f"retriever {r.get('name')}, stage {st.get('stage_name') or st.get('stage_id')}"
            p = st.get("parameters") or {}
            for s in p.get("searches") or []:
                out_name = str(s.get("feature_uri") or "").rsplit("/", 1)[-1]
                mode = (s.get("query") or {}).get("input_mode", "text")
                m = models.get(out_name) or {}
                if mode == "text" and m.get("cloud_realtime_query") is False:
                    add(where, f"a text query needs {out_name} at query time, and Mixpeek does not serve it in real "
                        "time: the retriever answers with no results and status degraded",
                        f"search a layer on {TEXT_DEFAULT} instead, or query with input_mode vector (a vector you embed) "
                        "or document")
            if st.get("stage_id") == "llm_filter" and (p.get("provider") == "mlx" or p.get("batch")):
                add(where, "Mixpeek's llm_filter judges each document with a hosted provider: no mlx, no batch mode",
                    f"set provider to a hosted one ({', '.join(defaults.get('providers.hosted'))}) and drop batch", blocking=False)
            if st.get("stage_id") == "llm_enrich" and (p.get("scope") == "all" or p.get("persist")):
                add(where, "Mixpeek's llm_enrich has no scope: all or persist yet", "drop scope and persist")
            if st.get("stage_id") == "subscribed_listing":
                add(where, "a marketplace listing runs on Mixpeek, under a subscription your organization holds",
                    "subscribe to the listing on Mixpeek first", blocking=False)
    for kind in ("alerts", "triggers", "webhooks"):
        if manifest.get(kind):
            add(kind, f"minipeek kept these for Mixpeek and did not run them, so they are untested", "none needed; "
                "they run on Mixpeek after apply", blocking=False)
    return out


# ---------------------------------------------------------------- 3. the quote


def inventory(ns) -> dict[str, dict[str, float]]:
    """Per bucket: its objects, and the text they carry in tokens (four characters a token), for the quote."""
    out = {}
    for b in ns.list("buckets"):
        rows = ns.rows("buckets", b["bucket_id"])
        props = ((b.get("bucket_schema") or {}).get("properties")) or {}
        text = [f for f, s in props.items() if isinstance(s, dict) and s.get("type") in ("text", "string")]
        chars = sum(len(str(r.get(f) or "")) for r in rows for f in text)
        out[b["bucket_name"]] = {"objects": len(rows), **({"tokens": max(1, chars // 4)} if chars else {})}
    return out


# ---------------------------------------------------------------- 6. verify


def _single_text_input(r: dict) -> str | None:
    req = [k for k, v in (r.get("input_schema") or {}).items() if isinstance(v, dict) and v.get("required")]
    return req[0] if len(req) == 1 else None


def pick_query(ns, retriever: str | None, query: str | None) -> tuple[str | None, str | None, str | None]:
    """(retriever, input name, query): the one named, else the first retriever with one required input, queried with
    the first words of the first object's text."""
    rs = ns.list("retrievers")
    r = next((x for x in rs if x["retriever_name"] == retriever), None) if retriever else \
        next((x for x in rs if _single_text_input(x)), None)
    if r is None:
        return None, None, None
    field = _single_text_input(r) or "query"
    if not query:
        for b in ns.list("buckets"):
            for row in ns.rows("buckets", b["bucket_id"])[:1]:
                props = ((b.get("bucket_schema") or {}).get("properties")) or {}
                for f, s in props.items():
                    if isinstance(s, dict) and s.get("type") == "text" and row.get(f):
                        query = " ".join(str(row[f]).split()[:8])
                        break
            if query:
                break
    return r["retriever_name"], field, query


def _identity(ns) -> list[str]:
    return [f for b in ns.list("buckets") for f in ((b.get("unique_key") or {}).get("fields") or [])] or ["document_id"]


def _ident(doc: dict, fields: list[str]) -> str:
    return "|".join(str(doc.get(f)) for f in fields)


def compare(local_docs: list[dict], cloud_docs: list[dict], fields: list[str], k: int = 5) -> dict:
    lo, cl = [_ident(d, fields) for d in local_docs[:k]], [_ident(d, fields) for d in cloud_docs[:k]]
    return {"same_top": bool(lo and cl and lo[0] == cl[0]), "local_top": lo[:1], "cloud_top": cl[:1],
            "overlap_at_k": len(set(lo) & set(cl)), "k": k, "matched_on": fields}


# ---------------------------------------------------------------- the whole push


class _Run:
    def __init__(self, say):
        self.steps: list[dict] = []
        self.say = say

    def step(self, name: str, ok: bool, t0: float, **info) -> dict:
        s = {"step": name, "ok": ok, "seconds": round(time.time() - t0, 2), **scrub(info)}
        self.steps.append(s)
        self.say(f"  {'ok' if ok else '--':>2}  {name:<9} " + (s.get("summary") or ""))
        return s


def push(svc, ns_name: str, api: str = "https://api.mixpeek.com", *, target: str | None = None, documents: bool = False,
         dry_run: bool = False, mode: str = "create_missing", email: str | None = None, accept_terms: bool = False,
         template: str | None = None, wait: float = 0, max_usd: float | None = None, queries_per_month: int = 0,
         accept_gaps: bool = False, verify: bool = True, retriever: str | None = None, query: str | None = None,
         verify_timeout: float = 300, say=lambda s: None) -> tuple[int, dict]:
    """Returns (exit code, result). The result is JSON-safe and holds no key. Rerun the same command to resume."""
    import yaml

    from .push import push_documents

    poll = float(os.environ.get("MINIPEEK_POLL_S") or 15)
    run, root = _Run(say), svc.store.root
    ns = svc.ns(ns_name)
    tname = target or ns.name
    result: dict[str, Any] = {"namespace": ns.name, "target": tname, "api": api, "steps": run.steps,
                              "person_must": [], "rerun": None}

    def finish(code, status, **extra):
        result.update(status=status, **scrub(extra))
        return code, result

    # 1. check, with nothing sent
    t0 = time.time()
    text = svc.export_manifest(ns, seed=not documents)
    if target and target != ns.name:
        text = text.replace(f"default: {ns.name}\n", f"default: {target}\n", 1)
    if documents:
        from .push import incompatible_vectors, preextracted
        from .signal_store import is_system

        text = preextracted(text)
        groups = {c["collection_name"]: ns.rows("collections", c["collection_id"]) for c in ns.list("collections")
                  if not is_system(c)}
        bad = [{"where": x.split(":", 1)[0], "what": x, "fix": "push without --documents and let Mixpeek extract it",
                "blocking": True} for x in incompatible_vectors(groups)]
    else:
        bad = []
    found = bad + gaps(yaml.safe_load(text), documents)
    blocking = [g for g in found if g["blocking"]]
    run.step("check", not blocking or accept_gaps, t0, gaps=found,
             summary=f"{len(found)} gap(s), {len(blocking)} blocking" if found else "the manifest runs on Mixpeek as is")
    if blocking and not accept_gaps:
        return finish(REFUSED, "refused_gaps", next="change what each gap's fix says and rerun, or pass "
                      "--accept-gaps to push anyway")

    # 2. key
    t0 = time.time()
    key, where = resolve_key(root, api)
    if not key:
        if not (email and accept_terms):
            run.step("key", False, t0, summary="no key: set MIXPEEK_API_KEY, or sign up with --email and --accept-terms")
            return finish(NEEDS_KEY, "needs_key", next="rerun with --email <the email of the person you work for> "
                          "--accept-terms (signs up for a Mixpeek key; terms at https://mixpeek.com/terms), "
                          "or set MIXPEEK_API_KEY")
        body = {"email": email, "accept_terms": True, "source": "minipeek",
                "agent_name": (os.environ.get("MINIPEEK_AGENT_NAME") or "minipeek")[:80]}
        if template:
            body["template"] = template
        code, r = _http(api, "POST", "/v1/signup/agent", body=body, timeout=60)
        if code != 200 or not isinstance(r, dict) or not r.get("api_key"):
            e = _err(r)
            hint = ("this email already has a signup waiting; its key was shown once to whoever made it. If that "
                    "was not this machine, confirm or block it from the email, or wait for it to expire (72 h)"
                    if code == 409 else e.get("message"))
            run.step("key", False, t0, summary=f"signup answered {code}", http_status=code, error=hint)
            return finish(ERROR, "signup_failed")
        key, where = r["api_key"], "signup"
        _remember(root, api, api_key=key, email=email, organization_id=r.get("organization_id"),
                  card_setup_url=r.get("card_setup_url"), key_expires_at=r.get("key_expires_at"),
                  signed_up_at=time.time(), source="minipeek", template=template)
    rec = saved(root, api)
    run.step("key", True, t0, key_from=where, organization_id=rec.get("organization_id"),
             summary={"env": "MIXPEEK_API_KEY", "saved": f"saved key ({_creds_path(root)})",
                      "signup": f"signed up {email}; key saved to {_creds_path(root)}"}[where])

    # 3. quote: answers before the signup is active, so the person sees the price with the two steps
    t0 = time.time()
    inv = inventory(ns)
    code, q = _http(api, "POST", "/v1/organizations/billing/estimate", key,
                    {"manifest": text, "inventory": inv, "queries_per_month": queries_per_month}, timeout=60)
    mq = (q.get("manifest_quote") or {}) if code == 200 and isinstance(q, dict) else {}
    index_usd = mq.get("index_usd")
    run.step("quote", code == 200, t0, inventory=inv, index_usd=index_usd, monthly_usd=mq.get("monthly_usd"),
             unpriced=mq.get("unpriced_collections"), assumptions=mq.get("assumptions"),
             summary=(f"indexing ${index_usd}, monthly ${mq.get('monthly_usd')}" if code == 200 else
                      f"no quote ({code}): {_err(q).get('message', '')[:160]}") +
             (" if Mixpeek extracts the objects; --documents carries the vectors, so the extraction part is not "
              "run" if documents and code == 200 else ""))
    if max_usd is not None and (not math.isfinite(max_usd) or max_usd < 0 or type(index_usd) not in (int, float)
                                or not math.isfinite(index_usd) or index_usd < 0 or mq.get("unpriced_collections")):
        return finish(REFUSED, "incomplete_quote", next="obtain a complete indexing quote before applying with --max-usd")
    if max_usd is not None and index_usd > max_usd:
        return finish(REFUSED, "over_budget", next=f"the quote ${index_usd} is above --max-usd {max_usd}")

    # 4. activate: validate is the probe; a pending signup answers 403 until its person is done
    t0, told = time.time(), False
    while True:
        boundary = uuid.uuid4().hex
        form = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"manifest_file\"; filename=\"manifest.yaml\"\r\n"
                "Content-Type: application/x-yaml\r\n\r\n").encode() + text.encode() + f"\r\n--{boundary}--\r\n".encode()
        code, v = _http(api, "POST", "/v1/manifest/validate", key, raw=form,
                        ctype=f"multipart/form-data; boundary={boundary}", timeout=120)
        pending = inactive(code, v)
        if not pending:
            break
        if not told:
            result["person_must"] = person_steps(pending, rec.get("email"))
            say("  the key works once your person does these two things:\n" +
                "\n".join(f"    {i}. {s}" for i, s in enumerate(result["person_must"], 1)))
            told = True
        if time.time() - t0 + poll > wait:
            run.step("activate", False, t0, missing=pending.get("missing"),
                     summary="waiting on the person: " + ", ".join(pending.get("missing") or []))
            result["rerun"] = "the same command; it resumes with the saved key (add --wait 3600 to keep polling)"
            return finish(WAITING, "waiting_for_person")
        time.sleep(poll)
    if code in (401, 403):
        run.step("activate", False, t0, http_status=code, error=_err(v).get("message"),
                 summary=f"the key was refused ({code})")
        return finish(ERROR, "key_refused", next="check MIXPEEK_API_KEY, or the saved key in " + str(_creds_path(root)))
    result["person_must"] = []  # whatever was asked is done
    run.step("activate", True, t0, summary="key active" + (" (after waiting on the person)" if told else ""))
    errs = (v.get("errors") or []) if isinstance(v, dict) else [_err(v)]
    ok = code == 200 and isinstance(v, dict) and v.get("valid", not errs)
    run.step("validate", bool(ok), t0, errors=errs, warnings=(v.get("warnings") if isinstance(v, dict) else None) or [],
             summary="valid" if ok else f"{len(errs) or 1} error(s) from Mixpeek")
    if not ok:
        return finish(REFUSED, "refused_by_mixpeek", next="fix each error Mixpeek named in minipeek, then rerun")

    # 5. apply, then the documents
    t0 = time.time()
    boundary = uuid.uuid4().hex
    form = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"manifest_file\"; filename=\"manifest.yaml\"\r\n"
            "Content-Type: application/x-yaml\r\n\r\n").encode() + text.encode() + f"\r\n--{boundary}--\r\n".encode()
    code, a = _http(api, "POST", "/v1/manifest/apply", key, raw=form, ctype=f"multipart/form-data; boundary={boundary}",
                    query=f"?mode={mode}" + ("&dry_run=true" if dry_run else "") +
                    # the seed is extracted on Mixpeek: wait for it, so a batch that fails is seen here, not later
                    (f"&wait_for_seed=true&deadline_seconds={int(verify_timeout)}" if not (dry_run or documents) else ""))
    a = a if isinstance(a, dict) else {"error": {"message": str(a)}}
    res = [{"type": x.get("resource_type"), "name": x.get("name") or x.get("resource_name"), "status": x.get("status"),
            **({"error": x.get("error")} if x.get("error") else {})} for x in a.get("resources") or []]
    seeds = [{k: b.get(k) for k in ("bucket", "batch_id", "status", "error", "documents_written", "failed_objects")
              if b.get(k) is not None}
             for b in a.get("seed_batches") or [] if isinstance(b, dict)]
    seed_bad = [b for b in seeds if str(b.get("status", "")).upper() not in ("COMPLETED", "")]
    ok = code == 200 and a.get("success", True) is not False and not seed_bad
    run.step("apply", ok, t0, dry_run=dry_run, resources=res, created=a.get("created_count"), seed_batches=seeds,
             manifest_sha256=hashlib.sha256(text.encode()).hexdigest(), revision=(a.get("revisions") or {}).get(tname),
             errors=a.get("errors") or ([] if ok else [_err(a)]), warnings=a.get("warnings") or [],
             summary=("would create " if dry_run else "created ") +
             (", ".join(f"{x['type']} {x['name']}" for x in res if x["status"] in ("created", "would_create"))
              or "nothing new") + "".join(f"; seed {b.get('bucket')} {b.get('status')}" for b in seed_bad))
    if not ok:
        return finish(ERROR, "seed_failed" if seed_bad and code == 200 else "apply_failed",
                      next="read the seed batch's error (GET /v1/buckets/<bucket>/batches/<batch_id>); the check "
                      "step names the known causes" if seed_bad else "fix the errors Mixpeek named, then rerun")
    if dry_run:
        return finish(DONE, "dry_run")
    if documents:
        t0 = time.time()
        try:
            d = push_documents(svc, ns.name, api, key=key, target=tname)
        except Exception as e:  # noqa: BLE001  a refusal or an HTTP error, scrubbed by step()
            run.step("documents", False, t0, error=str(e)[:1500], summary="documents refused")
            return finish(ERROR, "documents_failed")
        cols = d.get("collections") or {}
        run.step("documents", True, t0, collections={c: {k: v for k, v in x.items() if k != "dropped_payload_fields"}
                                                       for c, x in cols.items()},
                 summary=", ".join(f"{c}: {x.get('documents')}" for c, x in cols.items()))

    # 6. verify: the same query here and there
    nsid = None
    code, n = _http(api, "GET", f"/v1/namespaces/{tname}", key, timeout=60)
    if code == 200 and isinstance(n, dict):
        nsid = n.get("namespace_id")
    if verify:
        t0 = time.time()
        rname, field, qtext = pick_query(ns, retriever, query)
        if not rname or not qtext:
            run.step("verify", False, t0, summary="no retriever with one text input, or no text to query; pass "
                     "--retriever and --query")
        else:
            local = svc.execute(ns, rname, {"inputs": {field: qtext}, "limit": 10})["documents"]
            fields = _identity(ns) if not documents else ["document_id"]
            cloud, why = [], None
            while True:
                code, e = _http(api, "POST", f"/v1/retrievers/{rname}/execute", key,
                                {"inputs": {field: qtext}, "limit": 10}, ns=tname, timeout=120)
                if code == 200 and isinstance(e, dict):
                    cloud = e.get("documents") or e.get("results") or []
                    why = e.get("degraded") or None
                else:
                    why = [_err(e)]
                if cloud or why or time.time() - t0 + poll > verify_timeout:
                    break
                time.sleep(poll)  # the seed is still being extracted
            cmp_ = compare(local, cloud, fields)
            run.step("verify", cmp_["same_top"], t0, retriever=rname, query=qtext, **cmp_,
                     degraded=why, summary=(f"same top result on both ({cmp_['local_top'][0]}), "
                                            f"{cmp_['overlap_at_k']} of top {cmp_['k']} shared") if cmp_["same_top"]
                     else ("Mixpeek answered degraded: " + "; ".join(str(x.get("reason") or x.get("message"))
                                                                    for x in why)[:400] if why else
                           f"top results differ (here {cmp_['local_top']}, Mixpeek {cmp_['cloud_top'] or 'none yet'})"))

    # 7. report
    reach = {"namespace": tname, "namespace_id": nsid,
             "execute": f"POST {api.rstrip('/')}/v1/retrievers/<retriever>/execute with headers Authorization: Bearer "
                        f"$MIXPEEK_API_KEY and X-Namespace: {tname}",
             "mcp": "https://mcp.mixpeek.com/mcp (Authorization: Bearer $MIXPEEK_API_KEY)",
             "studio": "https://studio.mixpeek.com"}
    if where in ("saved", "signup"):
        reach["key"] = f"saved in {_creds_path(root)} under {_api_id(api)}"
    ok = all(s["ok"] for s in run.steps if s["step"] in ("apply", "documents", "verify"))
    return finish(DONE if ok else ERROR, "pushed" if ok else "pushed_with_problems", reach=reach)


def replay_heldout(svc, ns_name: str, retriever: str, dataset: dict, *, k: int = 5,
                   target: str | None = None, api: str = "https://api.mixpeek.com") -> dict:
    """Compare held-out top-k identities and F2 after a push. Only query inputs go to the remote retriever.

    Indexing mints new document ids. Require a stable result field and fail closed on malformed, partial or
    degraded responses, including for a query that should return nothing.
    """
    from urllib.parse import quote

    from .evaluate import held_of, score_query
    from .filters import get

    field = dataset.get("relevance_field")
    queries = dataset.get("queries") or []
    ids = [q["query_id"] for q in queries]
    if not field or k < 1 or not ids or len(set(ids)) != len(ids):
        raise ValueError("supply a relevance_field, unique query ids, at least one query and k >= 1")
    key, _ = resolve_key(svc.store.root, api)
    if not key:
        raise ValueError("set MIXPEEK_API_KEY or use a saved key")
    held = held_of(dataset)
    if not held.issubset(ids):
        raise ValueError("heldout_ids must match the query ids and their types")
    ns = svc.ns(ns_name)
    rows = []

    def rank(response):
        if (not isinstance(response, dict) or response.get("success") is False or response.get("partial")
                or response.get("degraded") or response.get("error") or response.get("errors")):
            raise ValueError("failed or degraded execution")
        docs = response.get("documents", response.get("results"))
        if not isinstance(docs, list) or not all(isinstance(d, dict) for d in docs):
            raise ValueError("missing document list")
        values = [get(d, field) for d in docs[:k]]
        if any(not isinstance(v, (str, int, float)) or v == "" for v in values):
            raise ValueError("missing relevance field")
        return values

    for q in queries:
        if q["query_id"] not in held:
            continue
        body = {"inputs": q["query_input"], "limit": k}
        local = svc.execute(ns, retriever, body)
        status, remote = _http(api, "POST", f"/v1/retrievers/{quote(retriever, safe='')}/execute", key,
                               body, ns=target or ns_name, timeout=120)
        row = {"query_id": q["query_id"], "same": False, "http_status": status}
        try:
            if status != 200:
                raise ValueError("Cloud execution failed")
            lo, cl = rank(local), rank(remote)
            truth = set(q["relevant_documents"])
            row.update(same=lo == cl, local_f2=score_query(lo, truth, k)["f2"], cloud_f2=score_query(cl, truth, k)["f2"])
        except ValueError as error:
            row["error"] = str(error)
        rows.append(row)
    return {"k": k, "same": all(r["same"] for r in rows), "queries": rows}
