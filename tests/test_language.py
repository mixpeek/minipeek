"""minipeek language: a typed tree of classes becomes one manifest, with every function, index and list from outside.

The registry here is a made-up one, so nothing in the test (or in language.py) depends on a real model."""
import json
import re
from pathlib import Path

import pytest
import yaml

from minipeek import language

SPEC = {
    "start": {"class": "film", "has": {"film/file": "video"}},
    "tree": {"class": "film", "name": "Film", "breakdowns": [{"key": "film/timed", "name": "Timed", "required": True, "slots": [
        {"key": "film/line", "name": "line", "required": True, "holds": {
            "class": "part/line", "name": "Line", "many": True, "breakdowns": [
                {"key": "part/span", "name": "Start and end", "required": True, "slots": [
                    {"key": "span/start", "required": True, "type": "seconds"}, {"key": "span/end", "required": True, "type": "seconds"}]},
                {"key": "line/said", "name": "Said", "required": True, "slots": [
                    {"key": "line/words", "name": "words", "required": True, "type": "text"},
                    {"key": "line/mood", "name": "mood", "required": True, "list": "moods"},
                    {"key": "line/by", "name": "speaker", "points": {"class": "person", "name": "Person", "match_only": "who someone is"}}]}]}},
        {"key": "film/region", "name": "region", "required": True, "holds": {
            "class": "part/region", "name": "Region", "many": True, "breakdowns": [
                {"key": "part/box", "name": "Place", "required": True, "slots": [
                    {"key": f"box/{k}", "required": True, "type": "share"} for k in ("left", "top", "width", "height")]}]}}]}]},
    "lists": {"moods": {"name": "Mood", "values": [{"id": "mood/calm", "label": "Calm", "says": "Unhurried."},
                                                   {"id": "mood/tense", "label": "Tense", "says": "On edge."}]}},
}


def _fn(i, reads, writes, pieces=True, category="x"):
    return {"id": i, "task": {"category": category, "best_at": i}, "identity": {"display_name": i},
            "function": {"contract": {"reads": reads, "writes": writes, "pieces": pieces}}}


def _index(i, mods, extractor, category="embedding", rank=1.0):
    return {"id": i, "rank_score": rank, "task": {"category": category, "modalities_in": mods},
            "card": {"fits": [], "local": "yes"}, "identity": {"hub_id": f"hub/{i}"},
            "mixpeek_wiring": {"extractors": [{"extractor": extractor}], "feature_uris": [f"mixpeek://{extractor}/{i}"]}}


# plugin records: one that stores fields, one defined by a prompt, and one per index model. A manifest names these, and
# never an extractor a model record happens to be wired to.
PLUGS = [{"name": "keep", "version": "v1", "reads": {}, "writes": {}, "pieces": False},
         {"name": "ask", "version": "v1", "reads": {}, "writes": {}, "parameters": {"prompt": None, "output_schema": None}},
         {"name": "words_a_index", "version": "v1", "reads": {"text": "text"}, "writes": {"embedding": "vector"}, "models": ["catalog://words-a"]},
         {"name": "words_b_index", "version": "v1", "reads": {"text": "text"}, "writes": {"embedding": "vector"}, "models": ["catalog://words-b"]},
         {"name": "pictures_a_index", "version": "v1", "reads": {"image": "image", "text": "text"}, "writes": {"embedding": "vector"},
          "models": ["catalog://pictures-a"]}]


def _catalog(path, recs):
    path.write_text(json.dumps({"models": recs, "plugins": PLUGS}))


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    recs = [_fn("talk-lines", ["video|audio"], {"text": "text", "span": "spans"}),
            _index("words-a", ["text"], "text_extractor@v1", rank=5), _index("words-b", ["text"], "text_extractor@v1", rank=1),
            _index("pictures-a", ["image", "text"], "image_extractor@v1")]
    f = tmp_path / "models.json"
    _catalog(f, recs)
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    return recs


def test_a_place_is_filled_by_the_function_that_fits_and_reported_unmet_where_none_does(catalog):
    c = language.Composer(yaml.safe_load(yaml.safe_dump(SPEC)), "films")
    m, report = c.compose()
    names = {x["name"] for x in m["collections"]}
    assert "film/timed" not in names and "film/line" in names  # two places hold many parts, so each is named by its slot
    line = next(x for x in m["collections"] if x["name"] == "film/line")
    assert line["feature_extractor"]["feature_extractor_name"] == "talk_lines"
    # every extractor is a plugin record named by its own name, and the namespace lists them; no built-in is named
    assert {"name": "talk_lines", "namespace": "films", "version": "v1", "source": {"marketplace": "talk_lines"}} in m["extractors"]
    used = {x["feature_extractor"]["feature_extractor_name"] for x in m["collections"]}
    assert used == {e["name"] for e in m["extractors"]} == {e["name"] for e in m["namespaces"][0]["feature_extractors"]}
    assert used <= {"talk_lines", "keep", "ask", "words_a_index", "pictures_a_index"} and all(set(e["source"]) == {"marketplace"} for e in m["extractors"])
    region = next(r for r in report if r["key"] == "film/region")
    assert region["state"] == "unmet" and "box" in region["why"]  # nothing writes a box, and nothing stands in for it
    assert next(r for r in report if r["key"] == "line/by")["state"] == "left"  # a record of its own, not required here


def test_a_list_is_a_taxonomy_joined_by_retrieval_and_the_best_ranked_record_indexes_each_kind(catalog):
    m, report = language.Composer(yaml.safe_load(yaml.safe_dump(SPEC)), "films").compose()
    ix = next(x for x in m["collections"] if x["name"] == "film/line__text")
    assert ix["feature_extractor"]["feature_extractor_name"] == "words_a_index"
    assert ix["taxonomy_applications"] == [{"taxonomy": "line/mood", "execution_mode": "materialize"}]
    tax = m["taxonomies"][0]
    # the query vector is named as the record's vector, the feature address's last part, as Mixpeek's attach reads it
    assert tax["config"]["input_mappings"] == [{"input_key": "query_embedding", "source_type": "vector", "path": "words-a"}]
    assert tax["config"]["retriever"] == "line-mood-lookup" and tax["config"]["source_collection"]["collection"] == "line-mood-labels"
    lookup = next(r for r in m["retrievers"] if r["name"] == "line-mood-lookup")
    assert lookup["stages"][0]["parameters"]["searches"][0]["feature_uri"] == "mixpeek://words_a_index@v1/words-a"  # rank 5 over rank 1
    rows = next(s for s in m["seed"] if s["bucket"] == "line-mood-labels")["objects"]
    assert [r["label"] for r in rows] == ["Calm", "Tense"] and rows[0]["texts"]["content"] == "Calm. Unhurried."
    assert {r["name"] for r in m["retrievers"]} >= {"pieces_by_text", "roots_by_text"}
    assert next(r for r in report if r["key"] == "line/mood")["state"] == "filled"


def test_among_functions_of_one_kind_measured_evidence_chooses(catalog, tmp_path, monkeypatch):
    def measured(i, score):
        r = _fn(i, ["video|audio"], {"text": "text", "span": "spans"}, category="transcription")
        r["evidence"] = {"items": [{"metric": "word error rate, inverted", "dataset": "the same clips", "score": score}]}
        return r
    f = tmp_path / "two.json"
    _catalog(f, [measured("talk-a", 0.71), measured("talk-b", 0.93)] + catalog[1:])
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    c = language.Composer(yaml.safe_load(yaml.safe_dump(SPEC)), "films")
    m, report = c.compose()
    line = next(x for x in m["collections"] if x["name"] == "film/line")
    assert line["feature_extractor"]["feature_extractor_name"] == "talk_b"
    r = next(r for r in report if r["key"] == "film/line" and r["state"] == "filled")
    assert r["chosen_by"] == "evidence" and r["evidence"][0]["kept"] == "talk-b" and r["fit_by_type"] == ["talk-a", "talk-b"]


def test_a_list_declared_after_a_levels_description_is_joined_through_that_description(catalog, tmp_path, monkeypatch):
    """A part whose words the LLM record writes, and a required list in a later breakdown: the list is joined through
    those words, and reported. It was dropped with no line in the report."""
    recs = catalog + [_fn("cuts", ["video"], {"span": "spans"}),
                      {"id": "asker", "identity": {"api_name": "asker"}, "task": {"category": "llm"}}]
    f = tmp_path / "more.json"
    _catalog(f, recs)
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    spec = {"start": {"class": "film", "has": {"film/file": "video"}}, "lists": SPEC["lists"],
            "tree": {"class": "film", "name": "Film", "breakdowns": [{"key": "film/cut", "name": "Cut", "required": True, "slots": [
                {"key": "film/shot", "name": "shot", "required": True, "holds": {"class": "part/shot", "name": "Shot", "many": True, "breakdowns": [
                    {"key": "part/span", "required": True, "slots": [{"key": "span/start", "required": True, "type": "seconds"},
                                                                       {"key": "span/end", "required": True, "type": "seconds"}]},
                    {"key": "shot/notes", "required": True, "slots": [{"key": "shot/about", "name": "about", "required": True, "type": "text"}]},
                    {"key": "shot/feel", "slots": [{"key": "shot/mood", "name": "mood", "required": True, "list": "moods"}]}]}}]}]}}
    c = language.Composer(spec, "films", "asker")
    c._judge = lambda q, schema: {"choice": "cuts", "reason": "its pieces are the shots", "fills": []}
    m, report = c.compose()
    mood = next(r for r in report if r["key"] == "shot/mood")
    assert mood["state"] == "filled" and mood["collection"] == "film/cut/shot_about__text"
    ix = next(x for x in m["collections"] if x["name"] == "film/cut/shot_about__text")
    assert ix["taxonomy_applications"] == [{"taxonomy": "shot/mood", "execution_mode": "materialize"}]


def test_a_video_with_no_picture_is_indexed_through_a_record_that_makes_its_frames(catalog, tmp_path, monkeypatch):
    """A picture index reads pictures. Where a level holds only a video, a plugin record that turns a video into
    pictures sits in front of the index; with no such record in the registry, that level has no picture index."""
    spec = yaml.safe_load(yaml.safe_dump(SPEC))
    m, _ = language.Composer(spec, "films").compose()
    assert "film__image" not in {x["name"] for x in m["collections"]}
    f = tmp_path / "frames.json"
    _catalog(f, catalog + [_fn("stills", ["video"], {"image": "image", "span": "spans"}, category="frames")])
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    c = language.Composer(spec, "films")
    c._judge = lambda q, schema: {"choice": "talk-lines", "reason": "lines", "fills": []}
    c.judge = {"id": "j"}
    m, _ = c.compose()
    by = {x["name"]: x for x in m["collections"]}
    assert by["film/frames"]["feature_extractor"]["feature_extractor_name"] == "stills" and by["film/frames"]["source"]["collection"] == "film"
    assert by["film__image"]["source"]["collection"] == "film/frames"
    assert by["film__image"]["feature_extractor"]["feature_extractor_name"] == "pictures_a_index"


def test_a_stems_sound_index_maps_the_pieces_own_sound(catalog, tmp_path, monkeypatch):
    """A record that separates a video's sound writes each piece's file as audio_url and cuts no clip, so the sound
    index over those pieces maps audio_url. Mapping video_segment_url named a field the pieces do not have, which
    Mixpeek refuses at validate."""
    stems = _fn("stems", ["video"], {"audio": "audio", "span": "spans"}, category="separation")
    plugs = PLUGS + [{"name": "stems", "version": "v1", "record": "stems", "reads": {"video": "video"},
                      "writes": {"audio": "audio", "span": "spans"}, "pieces": True, "code": "x"},
                     {"name": "sounds_a_index", "version": "v1", "reads": {"audio": "audio"}, "writes": {"embedding": "vector"},
                      "models": ["catalog://sounds-a"]}]
    f = tmp_path / "sound.json"
    f.write_text(json.dumps({"models": catalog + [stems, _index("sounds-a", ["audio"], "sounds_a_index@v1")], "plugins": plugs}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    c = language.Composer(yaml.safe_load(yaml.safe_dump(SPEC)), "films")
    c.compose()
    root = c.levels[0]
    assert "video" in root.keys
    mix = c._level_from_card("film/mix", root, stems, None)
    mix.place = "film/mix"  # a place of its own, so it is indexed (a level that only adds values is not)
    assert mix.keys["audio"] == "audio_url" and "video" not in mix.keys
    fe = next(fe for kind, _, fe, _ in c._index(mix) if kind == "audio")
    assert fe["input_mappings"] == {"video": "audio_url"}
