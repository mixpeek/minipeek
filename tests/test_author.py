"""minipeek author: a coding agent writes the extractor; the harness keeps tuning and held-out apart and scores it."""
import json
import re
import sys
import textwrap

import pytest
import yaml

from minipeek import author, choose as ch, publish
from minipeek.push import PushError

# each object's media is a text file holding a level; an object is loud when its level is above 5
LEVELS = {"o1": 1, "o2": 2, "o3": 3, "o4": 7, "o5": 8, "o6": 9, "h1": 4, "h2": 6, "h3": 5, "h4": 8,
          "h5": 2, "h6": 7, "h7": 3, "h8": 9}  # 8 held out: a 4-object win is inside the noise, and measure says so
HELD = ["h1", "h2", "h3", "h4", "h5", "h6", "h7", "h8"]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "mphome"))  # record environments are made here
    return tmp_path / "store"


@pytest.fixture
def key(tmp_path):
    media = tmp_path / "data" / "media"
    media.mkdir(parents=True)
    for oid, lv in LEVELS.items():
        (media / f"{oid}.txt").write_text(str(lv))
    k = tmp_path / "data" / "loud.key.yaml"
    k.write_text(yaml.safe_dump({"dataset": "loud", "version": 1, "truth": "source", "heldout_ids": HELD,
                                 "objects": {o: {"values": {"loud": lv > 5}} for o, lv in LEVELS.items()}}))
    (tmp_path / "data" / "loud.key.yaml.sources.json").write_text(
        json.dumps({"media": {o: f"media/{o}.txt" for o in LEVELS}}))
    return k


def record(folder, threshold, name="loud", extra_yaml=None, body=None):
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"name": name, "version": "v1", "reads": {"video": "text"}, "writes": {"loud": "boolean"},
           "pieces": False, "code": "run.py", "requires": [], "resources": {"timeout_s": 20}, **(extra_yaml or {})}
    (folder / "plugin.yaml").write_text(yaml.safe_dump(doc))
    (folder / "run.py").write_text(body or textwrap.dedent(f"""
        def run(item, params):
            return [{{"loud": float(open(item["path"]).read()) > {threshold}}}]
        """))
    return folder


def test_the_workspace_holds_the_tuning_objects_only(tmp_path, key):
    ws = tmp_path / "ws"
    author.init(ws, "say whether it is loud", key, baseline=record(tmp_path / "base", 0.5))
    assert sorted(p.stem for p in (ws / "media").iterdir()) == ["o1", "o2", "o3", "o4", "o5", "o6"]
    answers = yaml.safe_load((ws / "answers.tuning.yaml").read_text())
    assert sorted(answers["objects"]) == ["o1", "o2", "o3", "o4", "o5", "o6"] and "heldout_ids" not in answers
    for f in ws.rglob("*"):  # no held-out id, answer, or the full key's path anywhere the agent reads
        if f.is_file():
            text = f.read_text()
            # an id as a whole token: a temp folder's random name may hold "h6" inside it
            assert not any(re.search(rf"(?<![A-Za-z0-9]){h}(?![A-Za-z0-9])", text) for h in HELD), f
            assert str(key) not in text and "loud.key.yaml" not in text, f
    assert "8 more objects are held out" in (ws / "GOAL.md").read_text()
    with pytest.raises(author.AuthorError, match="already"):
        author.init(ws, "again", key)


def test_a_trial_scores_tuning_only_and_says_what_was_missed(tmp_path, key, home):
    ws = tmp_path / "ws"
    author.init(ws, "loud", key, record=record(tmp_path / "start", 7.5))
    rec = author.trial(ws, home)
    assert rec["score"] == pytest.approx(5 / 6, abs=1e-3) and rec["board"] and rec["errors"] == 0
    assert set(rec["objects"]) == {"o1", "o2", "o3", "o4", "o5", "o6"}
    assert rec["objects"]["o4"]["wrong_values"] == {"loud": {"want": True, "got": False}}
    last = (ws / "LAST.md").read_text()
    assert "o4" in last and "wrong values" in last and "o5" not in last.split("worst first")[1]
    assert (ws / ".trials" / "001" / "run.py").is_file()  # what scored this, kept for choose


def test_the_record_runs_in_its_own_environment(tmp_path, key, home):
    """A package the record does not declare is not there, even when the harness has it."""
    body = "import yaml\n\ndef run(item, params):\n    return [{'loud': True}]\n"
    ws = tmp_path / "ws"
    author.init(ws, "loud", key, record=record(tmp_path / "start", 0, body=body))
    with pytest.raises(author.AuthorError, match="does not load: ModuleNotFoundError"):
        author.trial(ws, home)


def test_an_object_that_runs_past_the_timeout_fails_and_the_rest_go_on(tmp_path, key, home):
    body = textwrap.dedent("""
        import time
        def run(item, params):
            if item["id"] == "o2":
                time.sleep(30)
            return [{"loud": float(open(item["path"]).read()) > 5}]
        """)
    ws = tmp_path / "ws"
    author.init(ws, "loud", key, record=record(tmp_path / "start", 0, body=body, extra_yaml={"resources": {"timeout_s": 2}}))
    rec = author.trial(ws, home)
    assert "o2" in rec["objects"] and "timeout" in rec["objects"]["o2"]["error"]
    assert rec["errors"] == 1 and rec["score"] is not None


STEPS = {"steps": [{"name": "read", "reads": {"video": "text"}, "writes": {"level": "number"}},
                   {"name": "decide", "reads": {"level": "number"}, "writes": {"loud": "boolean"},
                    "methods": ["above_7", "above_5"], "method": "above_7"}]}
STEP_BODY = textwrap.dedent("""
    from minipeek_steps import method, trace
    def run(item, params):
        level = float(open(item["path"]).read())
        trace("read", level)
        cut = {"above_7": 7, "above_5": 5}[method(params, "decide")]
        trace("decide", cut)
        return [{"loud": level > cut}]
    """)


def test_declared_steps_show_where_a_miss_came_from_and_one_step_can_be_swapped(tmp_path, key, home):
    ws = tmp_path / "ws"
    author.init(ws, "loud", key, record=record(tmp_path / "start", 0, extra_yaml=STEPS, body=STEP_BODY))
    rec = author.trial(ws, home)
    assert rec["score"] == pytest.approx(5 / 6, abs=1e-3)
    assert rec["objects"]["o4"]["steps"] == {"read": 7.0, "decide": 7}  # the read was right; the decision lost it
    assert "steps:" in (ws / "LAST.md").read_text()
    swapped = author.trial(ws, home, params={"steps": {"decide": "above_5"}})
    assert swapped["score"] == 1.0
    bad = {"steps": [{"name": "decide", "methods": ["a"], "method": "b"}]}
    with pytest.raises(author.AuthorError, match="not one of its methods"):
        author.check_steps(bad)


def test_the_loop_runs_any_agent_command_and_stops_on_patience(tmp_path, key, home):
    """A stand-in agent: each round it moves the threshold toward 5, as a coding agent would edit run.py."""
    agent = tmp_path / "agent.py"
    agent.write_text(textwrap.dedent("""
        import re, sys, pathlib
        run = pathlib.Path("record/run.py")
        t = float(re.search(r"> ([0-9.]+)", run.read_text())[1])
        run.write_text(run.read_text().replace(f"> {t}", f"> {max(5.0, t - 1.25)}"))
        """))
    ws = tmp_path / "ws"
    author.init(ws, "loud", key, record=record(tmp_path / "start", 8.75))
    out = author.run(ws, home, f"{sys.executable} {agent}", rounds=10, patience=2)
    st = author.status(ws)
    assert out["best"] == 1.0 and out["stop"].startswith("patience")
    assert [r["improved"] for r in st["rounds"]][-2:] == [False, False]
    assert all(r["exit"] == 0 for r in st["rounds"])


def test_choose_keeps_the_authored_record_only_on_a_held_out_win(tmp_path, key, home):
    ws = tmp_path / "ws"
    author.init(ws, "loud", key, record=record(tmp_path / "start", 5, name="authored"),
                baseline=record(tmp_path / "base", 0.5, name="base"))
    author.trial(ws, home)
    final = author.choose(ws, home, 0.02)
    assert final["outcome"] == "win" and final["promotable"] and final["heldout"]["finalist"] == 1.0
    assert final["heldout"]["baseline"] == 0.5
    publish.chosen(ws / "chosen")  # publish accepts it
    with pytest.raises(ch.Refused, match="read once"):  # the same extractor gets one held-out read
        author.choose(ws, home, 0.0)


def test_choose_refuses_to_promote_a_record_that_loses_on_held_out(tmp_path, key, home):
    ws = tmp_path / "ws"
    # threshold 7.5: tuning 5/6 beats the baseline's 3/6, held-out 3/4 is no worse... and a margin of 0.3 it misses
    author.init(ws, "loud", key, record=record(tmp_path / "start", 7.5, name="authored"),
                baseline=record(tmp_path / "base", 0.5, name="base"))
    author.trial(ws, home)
    final = author.choose(ws, home, 0.3)
    assert not final["promotable"] and not (ws / "chosen").exists()
    with pytest.raises(PushError):
        publish.chosen(ws / ".trials" / "001")


def test_an_agent_session_runs_through_mcp(tmp_path, key, monkeypatch):
    """init, trial, an edit by the agent, trial again, choose: the whole session as MCP tool calls."""
    import io

    from minipeek.mcp import serve
    from minipeek.store import Store

    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "store"))
    ws = tmp_path / "ws"

    def call(i, name, args):
        return {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": name, "arguments": args}}

    def session(msgs):
        out = io.StringIO()
        serve(Store(), io.StringIO("\n".join(json.dumps(m) for m in msgs) + "\n"), out)
        return {r["id"]: json.loads(r["result"]["content"][0]["text"]) for r in map(json.loads, out.getvalue().splitlines())
                if "result" in r and "content" in r["result"]}

    got = session([call(1, "author_init", {"workspace": str(ws), "goal": "loud", "key": str(key), "name": "mcp_loud",
                                           "baseline": str(record(tmp_path / "base", 0.5, name="base"))}),
                   call(2, "author_trial", {"workspace": str(ws)})])
    assert got[1]["tuning"] == 6 and got[1]["heldout"] == 8 and "held out" in got[1]["brief"]
    assert got[2]["score"] is not None and "Trial 1" in got[2]["report"]
    (ws / "record" / "run.py").write_text(  # the agent's edit
        "def run(item, params):\n    return [{'loud': float(open(item['path']).read()) > 5}]\n")
    got = session([call(3, "author_trial", {"workspace": str(ws)}), call(4, "author_choose", {"workspace": str(ws), "margin": 0.02}),
                   call(5, "author_status", {"workspace": str(ws)})])
    assert got[3]["score"] == 1.0
    assert got[4]["outcome"] == "win" and got[4]["promotable"]
    assert got[5]["choice"]["promotable"] and got[5]["trials"] == 2


def test_an_agent_that_fails_without_changing_the_record_stops_the_loop(tmp_path, key, home):
    """A wrong flag or a missing login exits non-zero and edits nothing: one round, not `patience` of them."""
    ws = tmp_path / "ws"
    author.init(ws, "loud", key, record=record(tmp_path / "start", 8.75))
    out = author.run(ws, home, f"{sys.executable} -c 'import sys; sys.exit(2)'", rounds=5, patience=3)
    st = author.status(ws)
    assert len(st["rounds"]) == 1 and st["rounds"][0]["exit"] == 2 and "without changing the record" in out["stop"]
