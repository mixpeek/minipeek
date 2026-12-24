"""`minipeek hosted`: every vendor's hosted model as a rival, reached directly or through the aggregator's one key."""
import json

import pytest
import yaml

from minipeek import defaults, hosted, llm, measure


def keys(monkeypatch, *present):
    for spec in llm._providers().values():
        for k in spec.get("keys") or []:
            monkeypatch.delenv(k, raising=False)
    for k in present:
        monkeypatch.setenv(k, "k")


def key_of(name):
    return llm._providers()[name]["keys"][0]


def spec(tmp_path, **more):
    objects = {f"o{i}": {"values": {"n": i % 3}} for i in range(12)}
    (tmp_path / "key.yaml").write_text(yaml.safe_dump({"dataset": "counts", "version": 1, "truth": "person",
                                                       "measures": ["value_accuracy"], "objects": objects}))
    (tmp_path / "items.json").write_text(json.dumps({o: {"text": f"item {o}"} for o in objects}))
    (tmp_path / "prompt.txt").write_text("Count the things.")
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump({"key": "key.yaml", "items": "items.json", "prompt": "prompt.txt",
                                                        "out": "out", **more}))
    return tmp_path / "spec.yaml"


def test_every_vendor_in_the_table_has_a_route_that_exists():
    t = defaults.get("llm.hosted")
    specs = llm._providers()
    assert len(t["vendors"]) >= 8 and t["aggregator"] in specs and t["as_of"]
    for name, v in t["vendors"].items():
        assert v.get("aggregated") and "/" in v["aggregated"], name
        if v.get("provider"):
            assert v["provider"] in specs, name
            assert specs[v["provider"]]["protocol"] in ("generate_content", "chat_completions", "messages")


def test_a_vendor_is_reached_directly_then_through_the_aggregator_then_is_absent(monkeypatch):
    t = defaults.get("llm.hosted")
    vendor = next(n for n, v in t["vendors"].items() if v.get("provider") and v.get("model"))
    v = t["vendors"][vendor]
    keys(monkeypatch, key_of(v["provider"]), key_of(t["aggregator"]))
    assert hosted.route(vendor) == {"vendor": vendor, "provider": v["provider"], "model": v["model"], "via": "direct"}
    keys(monkeypatch, key_of(t["aggregator"]))
    assert hosted.route(vendor) == {"vendor": vendor, "provider": t["aggregator"], "model": v["aggregated"], "via": "aggregator"}
    assert hosted.route(vendor, "pinned-1")["model"] == v["aggregated"].split("/")[0] + "/pinned-1"
    assert all("absent" not in r for r in hosted.routes())  # one key reaches every vendor
    keys(monkeypatch)
    r = hosted.route(vendor)
    assert key_of(v["provider"]) in r["absent"] and key_of(t["aggregator"]) in r["absent"]
    with pytest.raises(hosted.HostedError, match="unknown vendor"):
        hosted.route("nobody")


def test_a_plan_sends_nothing_and_a_run_writes_each_vendors_predictions(tmp_path, monkeypatch):
    t = defaults.get("llm.hosted")
    keys(monkeypatch, key_of(t["aggregator"]))
    two = list(t["vendors"])[:2]
    sp = spec(tmp_path, vendors=two)
    asked = []

    def ask(r, instruction, item, schema, here):
        asked.append((r["vendor"], item["text"]))
        if item["text"] == "item o1" and r["vendor"] == two[0]:
            raise RuntimeError("answered 500")
        return {"values": {"n": int(item["text"].split("o")[1]) % 3}}, {"tokens_in": 10, "tokens_out": 2}

    p = hosted.run(sp, ask=ask)
    key = measure.load_key(tmp_path / "key.yaml")
    tuning = measure.split_ids(key, "tuning")
    assert p["sent"] is False and not asked and p["calls"] == 2 * len(tuning) and not (tmp_path / "out").exists()

    r = hosted.run(sp, go=True, ask=ask, log=None)
    assert len(asked) == 2 * len(tuning) and not r["absent"]
    assert {i for _, i in asked} == {f"item {o}" for o in tuning}  # held-out objects were not sent
    rivals = yaml.safe_load((tmp_path / "out" / "rivals.yaml").read_text())
    assert [b["name"] for b in rivals["baselines"]] == [f"hosted-{v}" for v in two]
    for b in rivals["baselines"]:
        assert b["models"] == [t["vendors"][b["name"][7:]]["aggregated"]] and "heldout" not in b
        preds = json.loads(open(b["tuning"]).read())
        scored = measure.score(key, preds, "tuning")
        assert scored["measures"]["value_accuracy"] == (1.0 if "o1" not in tuning or b["name"] != f"hosted-{two[0]}" else
                                                        pytest.approx((len(tuning) - 1) / len(tuning)))
    asked.clear()
    r = hosted.run(sp, go=True, ask=ask, log=None)
    assert asked == [(two[0], "item o1")] if "o1" in tuning else not asked  # answers are kept; a failed call is asked again
    (tmp_path / "prompt.txt").write_text("Count the things twice.")
    assert hosted.run(sp, ask=ask)["calls"] == 2 * len(tuning)


def test_a_vendor_without_a_key_is_written_down_as_absent_and_a_cap_refuses(tmp_path, monkeypatch):
    t = defaults.get("llm.hosted")
    direct = next(n for n, v in t["vendors"].items() if v.get("provider") and v.get("model"))
    other = next(n for n in t["vendors"] if n != direct)
    keys(monkeypatch, key_of(t["vendors"][direct]["provider"]))
    sp = spec(tmp_path, vendors=[direct, other], max_calls=3)
    ask = lambda *a: ({"values": {"n": 0}}, {})  # noqa: E731
    with pytest.raises(hosted.HostedError, match="over max_calls 3"):
        hosted.run(sp, go=True, ask=ask)
    sp = spec(tmp_path, vendors=[direct, other])
    r = hosted.run(sp, go=True, ask=ask, log=None)
    assert [b["name"] for b in r["baselines"]] == [f"hosted-{direct}"]
    assert r["absent"] == [{"vendor": other, "reason": r["absent"][0]["reason"], "fixable": True}] and "no key" in r["absent"][0]["reason"]


def test_heldout_items_are_sent_only_when_asked_and_never_on_a_key_without_a_test(tmp_path, monkeypatch):
    t = defaults.get("llm.hosted")
    keys(monkeypatch, key_of(t["aggregator"]))
    sp = spec(tmp_path, vendors=list(t["vendors"])[:1])
    ask = lambda *a: ({"values": {"n": 0}}, {})  # noqa: E731
    r = hosted.run(sp, go=True, heldout=True, ask=ask, log=None)
    assert "heldout" in r["baselines"][0]
    k = yaml.safe_load((tmp_path / "key.yaml").read_text())
    k["test"] = None
    (tmp_path / "key.yaml").write_text(yaml.safe_dump(k))
    with pytest.raises(measure.MeasureError, match="no blind test"):
        hosted.run(sp, go=True, heldout=True, ask=ask)


def test_live_lists_what_each_vendor_released_since_the_tables_date():
    import time

    t = defaults.get("llm.hosted")
    vendor, v = next(iter(t["vendors"].items()))
    pre = v["aggregated"].split("/")[0]
    since = time.mktime(time.strptime(t["as_of"], "%Y-%m-%d"))
    rows = [{"id": f"{pre}/newer", "created": since + 86400}, {"id": f"{pre}/newer:batch", "created": since + 86400},
            {"id": f"{pre}/older", "created": since - 86400}, {"id": "someone/else", "created": since + 86400}]
    assert hosted.live(lambda url: {"data": rows})[vendor] == [f"{pre}/newer"]


def test_a_chat_request_leaves_out_what_was_not_asked_for(monkeypatch):
    t = defaults.get("llm.hosted")
    agg = t["aggregator"]
    sent = {}

    def post(url, body, headers):
        sent.update(body=body, url=url)
        return {"choices": [{"message": {"content": "{\"a\": 1}"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}

    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.delenv("MINIPEEK_LLM_MODEL", raising=False)
    _, parsed = llm.generate("say", schema={"type": "object"}, model="x/y", provider_name=agg, api_key="k", temperature=None)
    assert parsed == {"a": 1} and "temperature" not in sent["body"] and sent["body"]["model"] == "x/y"
    assert llm.LAST["tokens_in"] == 7 and llm.LAST["provider"] == agg


def test_a_vendor_whose_own_key_fails_is_reached_through_the_aggregator(tmp_path, monkeypatch):
    t = defaults.get("llm.hosted")
    direct = next(n for n, v in t["vendors"].items() if v.get("provider") and v.get("model"))
    v = t["vendors"][direct]
    keys(monkeypatch, key_of(v["provider"]), key_of(t["aggregator"]))
    sp = spec(tmp_path, vendors=[direct])
    seen = []

    def ask(r, *a):
        seen.append(r["via"])
        if r["via"] == "direct":
            raise RuntimeError("answered 429: no credits remaining")
        return {"values": {"n": 0}}, {}

    r = hosted.run(sp, go=True, ask=ask, log=None)
    n = len(measure.split_ids(measure.load_key(tmp_path / "key.yaml"), "tuning"))
    assert seen == ["direct"] + ["aggregator"] * n  # one failure, then the aggregator for the rest
    b = r["baselines"][0]
    assert b["models"] == [v["aggregated"]] and "its own key failed" in b["note"] and not r["absent"]


def test_a_vendor_that_never_answers_is_absent_not_a_rival_with_an_empty_file(tmp_path, monkeypatch):
    t = defaults.get("llm.hosted")
    keys(monkeypatch, key_of(t["aggregator"]))
    sp = spec(tmp_path, vendors=list(t["vendors"])[:1])

    def ask(*a):
        raise RuntimeError("answered 404")

    r = hosted.run(sp, go=True, ask=ask, log=None)
    assert not r["baselines"] and "every call failed" in r["absent"][0]["reason"]


def test_share_uploads_once_and_asks_for_a_fresh_link_after(tmp_path, monkeypatch):
    from minipeek import share

    f = tmp_path / "clip.mp4"
    f.write_bytes(b"0" * 100)
    calls, puts = [], []

    def call(method, url, key, ns, body=None):
        calls.append((method, url.split("/v1/")[1], body and body.get("create_object_on_confirm")))
        if method == "POST" and url.endswith("/uploads"):
            return {"upload_id": "upl_1", "presigned_url": "https://put.example/x"}
        if method == "GET":
            return {"presigned_url": "https://get.example/x?sig=1", "status": "COMPLETED"}
        return {}

    one = share.link(f, "b", "ns", key="k", home=tmp_path / "home", call=call, put=lambda *a: puts.append(a))
    assert one["uploaded"] and one["url"].startswith("https://get.example") and len(puts) == 1 and one["bytes"] == 100
    assert [c[0] for c in calls] == ["POST", "POST", "GET"] and calls[0][2] is False  # no bucket object is made
    two = share.link(f, "b", "ns", key="k", home=tmp_path / "home", call=call, put=lambda *a: puts.append(a))
    assert not two["uploaded"] and len(puts) == 1 and two["upload_id"] == "upl_1"
    monkeypatch.delenv("MIXPEEK_API_KEY", raising=False)
    with pytest.raises(share.ShareError, match="no key"):
        share.link(f, "b", "ns", key="", home=None, call=call)


def test_a_video_goes_to_a_chat_vendor_as_a_link_when_given_one(monkeypatch, tmp_path):
    sent = {}
    monkeypatch.setattr(llm, "_post", lambda url, body, headers: sent.update(body=body) or {"choices": [{"message": {"content": "{}"}}]})
    monkeypatch.delenv("MINIPEEK_LLM_MODEL", raising=False)
    agg = defaults.get("llm.hosted")["aggregator"]
    llm.generate("watch", video=tmp_path / "missing.mp4", video_url="https://get.example/x", model="x/y", provider_name=agg, api_key="k")
    parts = sent["body"]["messages"][0]["content"]
    assert {"type": "video_url", "video_url": {"url": "https://get.example/x"}} in parts and len(parts) == 2  # the file was not read


def test_a_host_that_refuses_the_schema_is_asked_in_words(monkeypatch):
    agg = defaults.get("llm.hosted")["aggregator"]
    bodies = []

    def post(url, body, headers):
        bodies.append(json.loads(json.dumps(body)))
        if "response_format" in body:
            raise RuntimeError("https://x answered 400: Invalid schema for response_format")
        return {"choices": [{"message": {"content": "Here it is: {\"a\": 2}"}}]}

    monkeypatch.setattr(llm, "_post", post)
    monkeypatch.delenv("MINIPEEK_LLM_MODEL", raising=False)
    _, parsed = llm.generate("say", schema={"type": "object"}, model="x/y", provider_name=agg, api_key="k")
    assert parsed == {"a": 2} and len(bodies) == 2 and "response_format" not in bodies[1]
    assert '{"type": "object"}' in bodies[1]["messages"][0]["content"][0]["text"]


def test_shots_show_other_tuning_answers_never_the_objects_own_or_a_held_out_one(tmp_path, monkeypatch):
    keys(monkeypatch, key_of(defaults.get("llm.hosted")["aggregator"]))
    sp = spec(tmp_path, shots=3, vendors=[next(iter(defaults.get("llm.hosted")["vendors"]))])
    k = yaml.safe_load((tmp_path / "key.yaml").read_text())
    k["heldout_ids"] = ["o10", "o11"]
    k["objects"]["o1"]["family"] = k["objects"]["o2"]["family"] = "same"
    (tmp_path / "key.yaml").write_text(yaml.safe_dump(k))
    s = hosted.load(sp)
    asked = {o: hosted.instruction(s, o) for o in s["key"]["objects"]}
    for o, text in asked.items():
        shown = [x for x in s["key"]["objects"] if f"item {x}\n" in text]
        assert len(shown) == 3 and o not in shown and not {"o10", "o11"} & set(shown), o
        assert text.startswith("Count the things.") and '"values"' in text
    assert "item o2\n" not in asked["o1"] and "item o1\n" not in asked["o2"]  # a sibling's answer would leak
    seen = {}
    r = hosted.run(sp, go=True, ask=lambda r, ins, item, schema, here: (seen.setdefault(item["text"], ins) and {"values": {"n": 0}}, {}), log=None)
    assert r["shots"] == 3 and seen["item o0"] == asked["o0"] and "item o10" not in seen  # held-out objects are not sent
    assert hosted.run(sp, go=False)["calls"] == 0  # cached per object and its examples


def test_the_aggregator_is_asked_only_for_hosts_that_do_not_keep_what_they_are_sent(monkeypatch):
    agg = defaults.get("llm.hosted")["aggregator"]
    keys(monkeypatch, key_of(agg))
    sent = {}
    monkeypatch.setattr(llm, "_post", lambda url, body, headers: sent.update(body) or {"choices": [{"message": {"content": "{}"}}]})
    llm.generate("q", text="t", model="some/model", provider_name=agg, temperature=None)
    assert sent["provider"] == {"data_collection": "deny"}


def test_a_key_out_of_credit_ends_its_calls_and_is_a_fixable_absence(tmp_path, monkeypatch):
    agg = defaults.get("llm.hosted")["aggregator"]
    keys(monkeypatch, key_of(agg))
    two = list(defaults.get("llm.hosted")["vendors"])[:2]
    calls = []

    def ask(r, ins, item, schema, here):
        calls.append(r["vendor"])
        if len(calls) > 3:
            raise RuntimeError("https://host answered 402: add credits")
        return {"values": {"n": 0}}, {}

    r = hosted.run(spec(tmp_path, vendors=two, workers=1), go=True, ask=ask, log=None)
    assert len(calls) == 4  # three answers, one refusal for payment, and nothing asked after it
    assert r["baselines"][0]["incomplete"].startswith(f"the {agg} key is out of credit")
    assert r["absent"] == [{"vendor": two[1], "reason": r["absent"][0]["reason"], "fixable": True}]


def test_a_refusal_about_requests_in_flight_is_waited_out_not_read_as_an_empty_account(tmp_path, monkeypatch):
    keys(monkeypatch, key_of(defaults.get("llm.hosted")["aggregator"]))
    one = list(defaults.get("llm.hosted")["vendors"])[:1]
    tries, waited = [], []

    def ask(r, ins, item, schema, here):
        tries.append(item["text"])
        if len(tries) in (2, 3):
            raise RuntimeError('answered 402: {"reason":"in_flight_budget_exhausted"}')
        return {"values": {"n": 0}}, {}

    r = hosted.run(spec(tmp_path, vendors=one), go=True, ask=ask, log=None, wait=waited.append)
    assert waited == defaults.get("llm.hosted")["in_flight_waits_s"][:2] and not r["absent"]
    assert "incomplete" not in r["baselines"][0] and len(tries) == 10  # eight tuning objects and two repeats
    assert hosted.load(spec(tmp_path))["max_tokens"] == defaults.get("llm.hosted")["max_tokens"]


def test_a_host_that_takes_the_schema_and_answers_nothing_is_asked_in_words(monkeypatch):
    agg = defaults.get("llm.hosted")["aggregator"]
    keys(monkeypatch, key_of(agg))
    bodies = []

    def post(url, body, headers):
        bodies.append(json.loads(json.dumps(body)))
        text = None if "response_format" in body else 'Here it is: {"n": 2}'
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}

    monkeypatch.setattr(llm, "_post", post)
    raw, parsed = llm.generate("q", text="t", model="some/model", provider_name=agg, temperature=None,
                               schema={"type": "object", "properties": {"n": {"type": "integer"}}})
    assert parsed == {"n": 2} and len(bodies) == 2 and "response_format" not in bodies[1]
    monkeypatch.setattr(llm, "_post", lambda *a: {"choices": [{"message": {"content": None}, "finish_reason": "length"}]})
    with pytest.raises(RuntimeError, match="answered with no text .finish: length"):
        llm.generate("q", text="t", model="some/model", provider_name=agg, temperature=None)


def test_vendors_are_asked_side_by_side_and_the_result_keeps_the_tables_order(tmp_path, monkeypatch):
    import threading
    import time as clock

    keys(monkeypatch, key_of(defaults.get("llm.hosted")["aggregator"]))
    four = list(defaults.get("llm.hosted")["vendors"])[:4]
    live, most, lock = [0], [0], threading.Lock()

    def ask(r, ins, item, schema, here):
        with lock:
            live[0] += 1
            most[0] = max(most[0], live[0])
        clock.sleep(0.02)
        with lock:
            live[0] -= 1
        return {"values": {"n": 0}}, {}

    r = hosted.run(spec(tmp_path, vendors=four, workers=4), go=True, ask=ask, log=None)
    assert most[0] > 1 and [b["name"] for b in r["baselines"]] == [f"hosted-{v}" for v in four]
    most[0] = 0
    one = spec(tmp_path, vendors=four, workers=1)
    (tmp_path / "prompt.txt").write_text("Count the things again.")  # a new prompt: nothing is cached
    hosted.run(one, go=True, ask=ask, log=None)
    assert most[0] == 1


def test_the_measured_setup_is_written_as_a_record_that_runs_and_never_shows_an_object_itself(tmp_path, monkeypatch):
    import importlib.util

    agg = defaults.get("llm.hosted")["aggregator"]
    keys(monkeypatch, key_of(agg))
    vendor = list(defaults.get("llm.hosted")["vendors"])[0]
    sp = spec(tmp_path, shots=3, vendors=[vendor])
    out = hosted.record(sp, vendor, tmp_path / "rec", "counter")
    d = tmp_path / "rec" / "counter" / "v1"
    plug = yaml.safe_load((d / "plugin.yaml").read_text())
    assert plug["visibility"] == "private" and plug["parameters"]["model"] == out["model"] and out["examples"] == 8
    m = importlib.util.spec_from_file_location("rec", d / "run.py")
    rec = importlib.util.module_from_spec(m)
    m.loader.exec_module(rec)
    seen = {}
    monkeypatch.setattr(llm, "generate", lambda ins, **k: seen.update(ins=ins, **k) or ("", {"values": {"n": 1}}))
    first = json.loads((d / "examples.json").read_text())[0]
    assert rec.run({"id": first["id"], "text": first["text"]}) == {"values": {"n": 1}}
    assert seen["ins"].count("Example ") == 3 and first["text"] + "\n" not in seen["ins"]
    assert seen["model"] == out["model"] and seen["provider_name"] == out["provider"] and seen["max_tokens"]
    assert rec.run({}) == {}
    monkeypatch.setattr(llm, "generate", lambda ins, **k: ("", {"values": {"n": int(k["text"][6:]) % 3}}))
    assert hosted.rerun(sp, d)["calls"] == 8
    again = hosted.rerun(sp, d, go=True)
    assert again["answered"] == 8 and again["measures"]["value_accuracy"] == 1.0 and (d / "rerun.tuning.json").exists()



def test_an_answer_cut_off_at_the_limit_is_asked_once_more_with_room(tmp_path, monkeypatch):
    keys(monkeypatch, key_of(defaults.get("llm.hosted")["aggregator"]))
    limits = []

    def generate(ins, **k):
        limits.append(k.get("max_tokens"))
        if len(limits) == 1:
            raise RuntimeError("some/model answered with no text (finish: length)")
        return "", {"values": {"n": 1}}

    monkeypatch.setattr(llm, "generate", generate)
    r = {"vendor": "v", "provider": defaults.get("llm.hosted")["aggregator"], "model": "some/model", "via": "aggregator"}
    assert hosted._ask(r, "q", {"text": "t"}, None, tmp_path, 100)[0] == {"values": {"n": 1}}
    assert limits == [100, 100 * defaults.get("llm.hosted")["length_retry_factor"]]


def label_spec(tmp_path, **more):
    items = {f"n{i}": {"text": f"clip {i}", "length": 10.0, "group": f"g{i % 4}"} for i in range(8)}
    (tmp_path / "new.json").write_text(json.dumps(items))
    (tmp_path / "a.txt").write_text("Mark the sections.")
    (tmp_path / "b.txt").write_text("Divide the clip into its sections.")
    vendor = list(defaults.get("llm.hosted")["vendors"])[0]
    (tmp_path / "label.yaml").write_text(yaml.safe_dump({"dataset": "clips", "items": "new.json", "prompts": ["a.txt", "b.txt"],
                                                         "vendor": vendor, "out": "labels", "key": "clips.key.yaml", **more}))
    return tmp_path / "label.yaml"


def two_passes(r, ins, item, schema, here):
    n = int(item["text"].split()[-1])
    second = "Divide" in ins
    spans = [{"start": 0.0, "end": 4.0, "label": "intro"}, {"start": 4.0, "end": 10.0, "label": "body" if not (second and n == 3) else "close"}]
    if second and n == 5:
        raise RuntimeError("refused")
    return {"spans": spans}, {}


def test_a_key_is_labelled_in_two_passes_and_keeps_only_what_they_agree_on(tmp_path, monkeypatch):
    keys(monkeypatch, key_of(defaults.get("llm.hosted")["aggregator"]))
    sp = label_spec(tmp_path)
    assert hosted.label(sp)["calls"] == 16  # the plan: nothing sent
    r = hosted.label(sp, go=True, ask=two_passes)
    key = measure.load_key(tmp_path / "clips.key.yaml")
    assert r["left_out"] == ["n5"] and len(key["objects"]) == 7 and "pass 2 n5" in r["failed"]
    assert [s["label"] for s in key["objects"]["n3"]["spans"]] == ["intro"]  # the passes disagreed on the second span
    assert key["truth"] == "model" and key["labelling"]["passes"] == 2 and key["objects"]["n0"]["family"] == "g0"
    assert r["agreement"] == round(13 / 14, 4) and measure.model_labelled(key)
    assert hosted.label(sp)["calls"] == 1  # only the refused call is asked again
    (tmp_path / "one.yaml").write_text(yaml.safe_dump({**yaml.safe_load(sp.read_text()), "prompts": ["a.txt"]}))
    with pytest.raises(hosted.HostedError, match="two or more"):
        hosted.label(tmp_path / "one.yaml")


def test_labelled_objects_join_an_existing_key_as_its_blind_test(tmp_path, monkeypatch):
    keys(monkeypatch, key_of(defaults.get("llm.hosted")["aggregator"]))
    dev = {f"d{i}": {"length": 10.0, "family": f"dev{i}", "spans": [{"start": 0.0, "end": 10.0, "label": "body"}]} for i in range(4)}
    vendor = list(defaults.get("llm.hosted")["vendors"])[0]
    lab = {"model": "m", "family": vendor, "prompt_version": "v1", "passes": 2, "agreement": {"all": 0.9}}
    (tmp_path / "dev.key.yaml").write_text(yaml.safe_dump({"dataset": "clips", "version": 1, "truth": "person", "test": None, "objects": dev}))
    with pytest.raises(hosted.HostedError, match="two kinds of truth"):
        hosted.label(label_spec(tmp_path, extend="dev.key.yaml"), go=True, ask=two_passes)
    (tmp_path / "dev.key.yaml").write_text(yaml.safe_dump({"dataset": "clips", "version": 1, "truth": "model", "labelling": lab,
                                                           "test": None, "objects": dev}))
    hosted.label(label_spec(tmp_path, extend="dev.key.yaml"), go=True, ask=two_passes)
    key = measure.load_key(tmp_path / "clips.key.yaml")
    assert sorted(measure.split_ids(key, "heldout")) == [f"n{i}" for i in (0, 1, 2, 3, 4, 6, 7)]
    assert sorted(measure.split_ids(key, "tuning")) == sorted(dev) and key["version"] == 2



def test_a_video_is_shown_as_pictures_taken_at_the_times_the_spec_names(tmp_path, monkeypatch):
    assert hosted.frame_times(30.0, 3) == [5.0, 15.0, 25.0]
    assert hosted.frame_times(30.0, {"spread": 2, "last": 3, "last_seconds": 6}) == [6.0, 18.0, 25.0, 27.0, 29.0]
    from minipeek import media

    monkeypatch.setattr(media, "duration", lambda p: 30.0)
    monkeypatch.setattr(media, "frames_at", lambda p, times, width=384: [b"jpg%d" % i for i in range(len(times))])
    seen = {}
    monkeypatch.setattr(llm, "generate", lambda ins, **k: seen.update(k) or ("", {"values": {"n": 1}}))
    r = {"vendor": "v", "provider": defaults.get("llm.hosted")["aggregator"], "model": "some/model", "via": "aggregator"}
    (tmp_path / "a.mp4").write_bytes(b"x")
    hosted._ask(r, "q", {"text": "the script", "video": "a.mp4"}, None, tmp_path, None, 3)
    assert seen["images"] == [b"jpg0", b"jpg1", b"jpg2"] and seen["video"] is None
    assert seen["text"].startswith("the script\n") and seen["text"].endswith("5.0, 15.0, 25.0.")


def test_a_run_counts_what_the_hosts_charged_and_stops_at_max_usd(tmp_path, monkeypatch):
    agg = defaults.get("llm.hosted")["aggregator"]
    keys(monkeypatch, key_of(agg))
    two = list(defaults.get("llm.hosted")["vendors"])[:2]
    asked = []

    def ask(r, ins, item, schema, here):
        asked.append(r["vendor"])
        return {"values": {"n": 0}}, {"tokens_in": 10, "tokens_out": 5, "cost_usd": 0.25}

    r = hosted.run(spec(tmp_path, vendors=two, workers=1, max_usd=1.0), go=True, ask=ask, log=None)
    assert len(asked) == 4 and r["spent_this_run_usd"] == 1.0 and r["cost_usd"] == 1.0
    assert r["baselines"][0]["cost_usd"] == 1.0 and "1.0 USD" in r["baselines"][0]["note"]
    assert "reached max_usd 1.0" in next(iter(r["baselines"][0]["failed"].values()))
    assert r["baselines"][0]["incomplete"] and r["absent"][0]["vendor"] == two[1] and r["absent"][0]["fixable"]
    monkeypatch.setattr(llm, "_post", lambda url, body, headers: {"choices": [{"message": {"content": "{}"}}],
                                                               "usage": {"prompt_tokens": 3, "completion_tokens": 2, "cost": 0.0125}})
    llm.generate("q", text="t", model="some/model", provider_name=agg, temperature=None)
    assert llm.LAST["cost_usd"] == 0.0125



def test_only_heldout_sends_the_held_out_objects_alone(tmp_path, monkeypatch):
    keys(monkeypatch, key_of(defaults.get("llm.hosted")["aggregator"]))
    one = list(defaults.get("llm.hosted")["vendors"])[:1]
    sp = spec(tmp_path, vendors=one)
    key = measure.load_key(tmp_path / "key.yaml")
    held = set(measure.split_ids(key, "heldout"))
    asked = []
    r = hosted.run(sp, go=True, only_heldout=True, ask=lambda r, ins, item, schema, here: (asked.append(item["text"]) or {"values": {"n": 0}}, {}), log=None)
    assert {x.split()[-1] for x in asked} == held and "tuning" not in r["baselines"][0] and r["baselines"][0]["heldout"]


def test_a_refusal_about_requests_in_flight_is_waited_out_for_every_caller(monkeypatch):
    import io
    import urllib.error

    waits, calls = [], []

    def urlopen(req, timeout=600):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 402, "pay", {}, io.BytesIO(b'{"reason":"in_flight_budget_exhausted"}'))
        return io.BytesIO(b'{"ok": true}')

    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda req, timeout=600: _Ctx(urlopen(req)))
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    assert llm._post("https://host/x", {}, {}) == {"ok": True} and waits == defaults.get("llm.hosted")["in_flight_waits_s"][:1]


class _Ctx:
    def __init__(self, f):
        self.f = f

    def __enter__(self):
        return self.f

    def __exit__(self, *a):
        return False



def test_similar_examples_are_the_most_alike_and_never_from_the_objects_group(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_EMBEDDINGS", "hash")
    keys(monkeypatch, key_of(defaults.get("llm.hosted")["aggregator"]))
    sp = spec(tmp_path, shots=2, shots_pick="similar")
    k = yaml.safe_load((tmp_path / "key.yaml").read_text())
    k["test"] = None
    k["objects"]["o1"]["family"] = k["objects"]["o2"]["family"] = "same"
    (tmp_path / "key.yaml").write_text(yaml.safe_dump(k))
    words = {"o1": "red car insurance quote", "o2": "red car insurance quote today", "o3": "red car insurance", "o4": "dog food bowl",
             "o5": "car insurance savings"}
    (tmp_path / "items.json").write_text(json.dumps({o: {"text": words.get(o, f"unrelated words number {o}"),
                                                         **({"traits": {"speech": o in ("o1", "o4")}})} for o in k["objects"]}))
    s = hosted.load(sp)
    text = hosted.instruction(s, "o1")
    first, second = text.index("Example 1:"), text.index("Example 2:")
    assert "red car insurance\nAnswer" in text[first:second] and "car insurance savings" in text[second:]
    assert "quote today" not in text  # o2 is the most alike and is left out: it is of o1's group
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump({**yaml.safe_load(sp.read_text()), "shots_pick": "random"}))
    with pytest.raises(hosted.HostedError, match="order or similar"):
        hosted.load(tmp_path / "bad.yaml")


def test_a_vendor_is_reached_through_a_command_on_this_machine(tmp_path, monkeypatch):
    import subprocess

    keys(monkeypatch)  # no key at all
    specs = llm._providers()
    name = next(n for n, sp in specs.items() if sp["protocol"] == "command" and sp.get("image_flag"))
    vendor = list(defaults.get("llm.hosted")["vendors"])[1]
    assert hosted.route(vendor, provider=name) == {"vendor": vendor, "provider": name, "via": "command", "model": f"{name} default"}
    with pytest.raises(hosted.HostedError, match="the providers are"):
        hosted.route(vendor, provider="nothing")
    ran = {}

    def run(argv, **k):
        ran["argv"] = argv
        out = argv[argv.index("-o") + 1]
        open(out, "w").write('{"values": {"n": 2}}')
        if "--output-schema" in argv:
            ran["schema"] = json.loads(open(argv[argv.index("--output-schema") + 1]).read())
        ran["pictures"] = [open(argv[i + 1], "rb").read() for i, a in enumerate(argv) if a == specs[name]["image_flag"]]
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    raw, parsed = llm.generate("Count.", text="item", images=[b"a", b"b"], provider_name=name, temperature=None,
                               schema={"type": "object", "properties": {"values": {"type": "object"}}})
    assert parsed == {"values": {"n": 2}} and ran["pictures"] == [b"a", b"b"] and "Count.\n\nitem" in ran["argv"]
    assert "-m" not in ran["argv"] and ran["schema"]["type"] == "object"  # no model named: the account's own
    llm.generate("Count.", provider_name=name, temperature=None, model="some-model", schema={"type": "object"})
    assert ran["argv"][ran["argv"].index("-m") + 1] == "some-model"
    sp = spec(tmp_path, vendors=[vendor], providers={vendor: name}, schema=None)
    assert hosted.run(sp)["sent"] is False  # the plan is free to read
    with pytest.raises(hosted.HostedError, match="no model named"):  # a measured run names the model that answers
        hosted.run(sp, go=True, log=None)
    with pytest.raises(hosted.HostedError, match="no model named"):
        hosted.record(sp, vendor, tmp_path / "rec", "x")
    r = hosted.run(spec(tmp_path, vendors=[vendor], providers={vendor: name}, models={vendor: "some-model"}, schema=None), go=True, log=None)
    assert r["baselines"][0]["models"] == ["some-model"] and "reached command" in r["baselines"][0]["note"]


def test_the_command_route_pins_effort_closes_input_and_makes_the_schema_strict(monkeypatch):
    import subprocess

    keys(monkeypatch)
    specs = llm._providers()
    name = next(n for n, sp in specs.items() if sp["protocol"] == "command" and sp.get("schema_strict"))
    seen = {}

    def run(argv, **k):
        seen.update(argv=argv, stdin=k.get("stdin"), schema=json.loads(open(argv[argv.index("--output-schema") + 1]).read()))
        open(argv[argv.index("-o") + 1], "w").write('{"spans": []}')
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    schema = {"type": "object", "properties": {"spans": {"type": "array", "items": {"type": "object", "properties": {
        "start": {"type": "number"}, "kind": {"type": "string", "enum": ["a", "b"]}}, "required": ["start"]}}}, "required": ["spans"]}
    llm.generate("Divide.", images=[b"one", b"two"], provider_name=name, temperature=None, schema=schema)
    argv = seen["argv"]
    flag = specs[name]["image_flag"]
    assert argv.index("Divide.") < argv.index(flag) and argv.count(flag) == 2  # the prompt, then the pictures
    assert any("effort=" + specs[name]["values"]["effort"] in a for a in argv) and seen["stdin"] == subprocess.DEVNULL
    item = seen["schema"]["properties"]["spans"]["items"]
    assert seen["schema"]["additionalProperties"] is False and item["additionalProperties"] is False
    assert item["required"] == ["start", "kind"] and item["properties"]["kind"]["type"] == ["string", "null"]
    assert None in item["properties"]["kind"]["enum"] and item["properties"]["start"]["type"] == "number"


def test_the_measured_setup_is_written_as_a_manifest_that_applies_and_answers(tmp_path, home, monkeypatch):
    import minipeek

    keys(monkeypatch, key_of(defaults.get("llm.hosted")["aggregator"]))
    vendor = list(defaults.get("llm.hosted")["vendors"])[0]
    (tmp_path / "s.json").write_text(json.dumps({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}))
    sp = spec(tmp_path, shots=2, vendors=[vendor], schema="s.json")
    (tmp_path / "prompt.txt").write_text('Count the things. Answer as {"n": number}.')
    out = hosted.manifest(sp, vendor, "counter", tmp_path / "m.yaml")
    doc = yaml.safe_load((tmp_path / "m.yaml").read_text())
    fe = doc["collections"][0]["feature_extractor"]
    assert fe["feature_extractor_name"] == "llm_function" and fe["parameters"]["reads"] == ["text"] and out["model"]
    assert fe["parameters"]["prompt"].count("Example ") == 2 and fe["parameters"]["prompt"].endswith("{text}")
    assert (tmp_path / "m.yaml").read_text().startswith("# counter: the setup")
    assert doc["extractors"] == [{"name": "llm_function", "namespace": "counter", "version": "v1", "source": {"marketplace": "llm_function"}}]
    asked = []
    monkeypatch.setattr(llm, "generate", lambda prompt, **k: (asked.append(prompt), ("", {"n": 3}))[1])
    svc = minipeek.local()
    assert svc.apply_manifest((tmp_path / "m.yaml").read_text())["success"]
    ns = svc.ns("counter")
    svc.create_objects(ns, "items", [{"text": "three apples"}])
    svc.create_batch(ns, "items", {"auto_submit": True})
    rows = ns.rows("collections", ns.find("collections", "counter")["collection_id"])
    assert rows and rows[0]["n"] == 3 and 'Answer as {"n": number}.' in asked[0] and asked[0].endswith("three apples")
