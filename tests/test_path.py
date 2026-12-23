"""The whole path to a state-of-the-art extractor, command by command, with the vendors played by a function: a case is
started, a blind test is labelled in two passes, every vendor is measured, the best setup is written as a record and
run again, the verdict reads the blind test once, and the rubric passes every stage. If a step of the path stops
fitting the next one, this fails."""
import json

import yaml

from minipeek import defaults, hosted, llm, measure, rubric
from minipeek import verdict_files as judge


def truth(n):
    cut = 2.0 + n % 5
    return [{"start": 0.0, "end": cut, "label": "intro"}, {"start": cut, "end": 10.0, "label": "body"}]


def test_the_path_from_an_empty_folder_to_every_stage_passing(tmp_path, home, monkeypatch):
    t = defaults.get("llm.hosted")
    vendors = list(t["vendors"])
    labeller, winner = vendors[0], vendors[1]
    for spec in llm._providers().values():
        for k in spec.get("keys") or []:
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(llm._providers()[t["aggregator"]]["keys"][0], "k")
    monkeypatch.setattr("minipeek.preflight.record_problems", lambda folder, **k: {"problems": [], "validators": ["copied rules"]})

    # 1. a case to fill in
    assert sorted(rubric.init(tmp_path / "case", "cuts")["wrote"]) == ["CRITERIA.md", "case.yaml", "research.json"]
    (tmp_path / "case" / "research.json").write_text(json.dumps({"considered": [
        {"what": "a paper", "kind": "paper", "decision": "in", "why": "the closest published method"}]}))

    # 2. the answer key: eight tuning objects exist, a blind test of 24 more is labelled in two passes
    lab = {"model": t["vendors"][labeller]["aggregated"].split("/")[-1], "family": labeller, "prompt_version": "v1", "passes": 2,
           "agreement": {"all": 1.0}}
    dev = {f"d{i}": {"length": 10.0, "family": f"dev{i}", "spans": truth(i)} for i in range(8)}
    (tmp_path / "dev.key.yaml").write_text(yaml.safe_dump({"dataset": "cuts", "version": 1, "truth": "model", "labelling": lab,
                                                           "test": None, "objects": dev}))
    new = {f"n{i}": {"text": f"clip {100 + i}", "length": 10.0, "group": f"new{i}"} for i in range(24)}
    (tmp_path / "new.json").write_text(json.dumps(new))
    for f in ("a.txt", "b.txt", "prompt.txt"):
        (tmp_path / f).write_text(f"Find the cut ({f}).")
    (tmp_path / "label.yaml").write_text(yaml.safe_dump({"dataset": "cuts", "items": "new.json", "prompts": ["a.txt", "b.txt"],
                                                         "vendor": labeller, "out": "labels", "key": "key.yaml", "extend": "dev.key.yaml"}))

    def answer(r, ins, item, schema, here):
        n = int(item["text"].split()[-1])
        right = r["vendor"] in (labeller, winner)
        return {"spans": truth(n) if right else [{"start": 0.0, "end": 10.0, "label": "body"}]}, {}

    assert hosted.label(tmp_path / "label.yaml", go=True, ask=answer)["objects"] == 24
    key = measure.load_key(tmp_path / "key.yaml")
    assert len(measure.split_ids(key, "heldout")) == 24 and len(measure.split_ids(key, "tuning")) == 8

    # 3. every vendor but the labeller's, on both splits
    items = {**{f"d{i}": {"text": f"clip {i}"} for i in range(8)}, **{k: {"text": v["text"]} for k, v in new.items()}}
    (tmp_path / "items.json").write_text(json.dumps(items))
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump({"key": "key.yaml", "items": "items.json", "prompt": "prompt.txt", "out": "out",
                                                        "shots": 3, "vendors": vendors[1:], "max_calls": 1000}))
    ran = hosted.run(tmp_path / "spec.yaml", go=True, heldout=True, ask=answer, log=None)
    assert not ran["absent"] and len(ran["baselines"]) == len(vendors) - 1

    # 4. the best setup as a record, and the record run again
    made = hosted.record(tmp_path / "spec.yaml", winner, tmp_path / "record", "cuts")
    monkeypatch.setattr(llm, "generate", lambda ins, **k: ("", {"spans": truth(int(k["text"].split()[-1]))}))
    again = hosted.rerun(tmp_path / "spec.yaml", made["record"], go=True)
    assert again["measures"]["labelled_span_f1"] == 1.0

    # 5. the verdict: the winner against today's method and every other vendor, the blind test read once
    for split in ("tuning", "heldout"):
        ids = measure.split_ids(key, split)
        (tmp_path / f"today.{split}.json").write_text(json.dumps({i: {"spans": []} for i in ids}))
    rivals = yaml.safe_load((tmp_path / "out" / "rivals.yaml").read_text())
    mine = next(b for b in rivals["baselines"] if b["name"] == f"hosted-{winner}")
    rivals["baselines"] = [b for b in rivals["baselines"] if b is not mine]
    (tmp_path / "out" / "others.yaml").write_text(yaml.safe_dump(rivals))
    (tmp_path / "judge.yaml").write_text(yaml.safe_dump({
        "name": "cuts", "key": "key.yaml", "metric": "labelled_span_f1", "margin": 0.02,
        "candidates": [{"name": "reader", "tuning": f"out/{winner}.tuning.json", "heldout": f"out/{winner}.heldout.json",
                        "models": mine["models"]}],
        "baselines": [{"name": "today", "tuning": "today.tuning.json", "heldout": "today.heldout.json", "models": []}],
        "rivals": ["out/others.yaml"]}))
    choice = judge.judge(tmp_path / "judge.yaml", home, python_env=False)
    assert choice["kept"] and choice["promotable"] and choice["outcome"] == "win_on_model_labels"
    (tmp_path / "choice.json").write_text(json.dumps(choice, default=str))

    # 6. the rubric: every stage
    (tmp_path / "case" / "case.yaml").write_text(yaml.safe_dump({
        "name": "cuts", "criteria": "CRITERIA.md", "research": "research.json", "key": "../key.yaml", "record": "../record/cuts/v1",
        "choice": "../choice.json", "hosted": ["../out/rivals.yaml"], "incumbent": "today",
        "specialist": {"none": "nothing published on this task"},
        "excluded": {labeller: "its model made the labels, so it cannot be a rival on them"}}))
    r = rubric.check(tmp_path / "case" / "case.yaml")
    assert r["state_of_the_art"], rubric.words(r)
