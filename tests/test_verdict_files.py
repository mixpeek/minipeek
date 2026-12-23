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
