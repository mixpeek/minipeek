"""`minipeek judge` specs: what a spec may name beyond its own candidates and baselines."""


def test_a_hosted_runs_rivals_file_joins_the_baselines(tmp_path):
    import yaml

    from minipeek import verdict_files as vf

    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "a.tuning.json").write_text("{}")
    (tmp_path / "out" / "rivals.yaml").write_text(yaml.safe_dump({"baselines": [
        {"name": "hosted-a", "models": ["a/1"], "tuning": "somewhere/else/out/a.tuning.json", "code": "gone.txt",
         "command": "minipeek hosted run", "note": "n", "failed": {"o1": "x"}}]}))
    (tmp_path / "j.yaml").write_text(yaml.safe_dump({"name": "x", "key": "key.yaml", "margin": 0.02,
                                                     "candidates": [{"name": "c", "tuning": "c.json"}],
                                                     "baselines": [{"name": "b", "tuning": "b.json"}], "rivals": ["out/rivals.yaml", {"file": "out/rivals.yaml", "prefix": "plain-"}]}))
    spec = vf.load_spec(tmp_path / "j.yaml")
    assert [b["name"] for b in spec["baselines"]] == ["b", "hosted-a", "plain-hosted-a"]
    assert spec["baselines"][1]["tuning"] == str(tmp_path / "out" / "a.tuning.json") and "code" not in spec["baselines"][1]



def test_variants_join_the_candidates_and_a_baseline_may_have_held_out_alone(tmp_path):
    import pytest
    import yaml

    from minipeek import verdict_files as vf

    (tmp_path / "out").mkdir()
    for f in ("a.tuning.json", "a.heldout.json"):
        (tmp_path / "out" / f).write_text("{}")
    (tmp_path / "out" / "rivals.yaml").write_text(yaml.safe_dump({"baselines": [
        {"name": "hosted-a", "models": ["a/1"], "tuning": "out/a.tuning.json", "heldout": "out/a.heldout.json"}]}))
    doc = {"name": "x", "key": "key.yaml", "margin": 0.02, "variants": ["out/rivals.yaml"],
           "baselines": [{"name": "specialist", "heldout": "s.heldout.json"}]}
    (tmp_path / "j.yaml").write_text(yaml.safe_dump(doc))
    spec = vf.load_spec(tmp_path / "j.yaml")
    assert [c["name"] for c in spec["candidates"]] == ["hosted-a"] and spec["baselines"][0]["name"] == "specialist"
    (tmp_path / "j.yaml").write_text(yaml.safe_dump({**doc, "variants": [], "candidates": [{"name": "c", "heldout": "c.json"}]}))
    with pytest.raises(vf.JudgeError, match="name and tuning"):
        vf.load_spec(tmp_path / "j.yaml")
