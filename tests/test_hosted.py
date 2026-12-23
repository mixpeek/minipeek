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
    hosted.run(sp, go=True, ask=ask, log=None)
    assert not asked  # cached, the failed object too: a rerun sends only what a changed prompt or model needs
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
    assert r["absent"] == [{"vendor": other, "reason": r["absent"][0]["reason"]}] and "no key" in r["absent"][0]["reason"]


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
