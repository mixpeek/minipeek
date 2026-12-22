"""An llm_function's answers are kept and reused: a run made again asks nothing, a file of answers shipped with a
manifest serves another home that holds the same media, and MINIPEEK_LLM_FRESH asks again."""
import json

from minipeek import llm, llm_functions as lf

PARAMS = {"model": "m", "prompt": "what happens here?", "reads": ["video"], "output_schema": {"type": "object", "properties": {"says": {"type": "string"}}}}


def _row(tmp_path, name="a.mp4", data=b"same bytes"):
    f = tmp_path / name
    f.write_bytes(data)
    return {"source_video_url": str(f), "start_time": 1.0, "end_time": 2.5}


def test_an_answer_is_asked_once_and_filed_by_the_media_not_its_path(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    asked = []
    monkeypatch.setattr(llm, "generate", lambda prompt, **k: (asked.append(prompt), ("raw", {"says": f"answer {len(asked)}"}))[1])
    fn = lf.llm_function
    assert fn(_row(tmp_path), PARAMS, None)[0]["says"] == "answer 1"
    assert fn(_row(tmp_path), PARAMS, None)[0]["says"] == "answer 1" and len(asked) == 1      # kept
    moved = _row(tmp_path / "elsewhere" if (tmp_path / "elsewhere").mkdir() is None else tmp_path, "renamed.mp4")
    assert fn(moved, PARAMS, None)[0]["says"] == "answer 1" and len(asked) == 1               # the same bytes under another path
    assert fn({**_row(tmp_path), "end_time": 9.0}, PARAMS, None)[0]["says"] == "answer 2"     # another span is another question
    assert fn(_row(tmp_path, "b.mp4", b"other bytes"), PARAMS, None)[0]["says"] == "answer 3"

    # a second, empty home given the first one's answers as a shipped file asks nothing
    shipped = tmp_path / "shipped.json"
    shipped.write_text((tmp_path / "home" / "llm-answers.json").read_text())
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home2"))
    monkeypatch.setenv("MINIPEEK_LLM_ANSWERS", str(shipped))
    assert fn(_row(tmp_path), PARAMS, None)[0]["says"] == "answer 1" and len(asked) == 3
    assert json.loads(shipped.read_text()) == json.loads((tmp_path / "home" / "llm-answers.json").read_text())  # never written

    monkeypatch.setenv("MINIPEEK_LLM_FRESH", "1")
    assert fn(_row(tmp_path), PARAMS, None)[0]["says"] == "answer 4"                          # asked again on request


def test_a_reply_that_does_not_fit_the_declared_schema_raises_and_is_not_kept(tmp_path, monkeypatch):
    """A free-text reply used to be stored as {"answer": ...}, so every field the schema promised was silently missing."""
    import pytest

    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(llm, "generate", lambda prompt, **k: ("I cannot tell", None))
    with pytest.raises(ValueError, match="output_schema"):
        lf.llm_function(_row(tmp_path), PARAMS, None)
    assert not (tmp_path / "home" / "llm-answers.json").exists()
    free = {k: v for k, v in PARAMS.items() if k != "output_schema"}
    assert lf.llm_function(_row(tmp_path), free, None)[0]["answer"] == "I cannot tell"   # no schema: the text is the answer


def test_an_object_of_the_wrong_shape_raises_and_a_kept_one_is_checked_too(tmp_path, monkeypatch):
    """An empty {} or an object with other field names passed the first check (is it an object?)."""
    import pytest

    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    strict = {**PARAMS, "output_schema": {"type": "object", "required": ["says"], "properties": {"says": {"type": "string"}}}}
    for reply in ({}, {"said": "x"}, {"says": 3}):
        monkeypatch.setattr(llm, "generate", lambda prompt, r=reply, **k: ("raw", r))
        with pytest.raises(ValueError, match="output_schema"):
            lf.llm_function(_row(tmp_path), strict, None)
    assert not (tmp_path / "home" / "llm-answers.json").exists()      # nothing wrong was kept
    lf.keep_answer(lf.answer_key(_row(tmp_path), strict, strict["prompt"]), {"said": "kept before the check"})
    with pytest.raises(ValueError, match="says"):
        lf.llm_function(_row(tmp_path), strict, None)
    monkeypatch.setattr(llm, "generate", lambda prompt, **k: ("raw", {"says": "fine"}))
    assert lf.llm_function(_row(tmp_path, "b.mp4", b"b"), strict, None)[0]["says"] == "fine"
