"""A manifest names plugin records by their own name (source.marketplace), and minipeek runs each from what the record
is: its code, the model it names, or the fields it stores. The registry here is made up, so nothing depends on a real
model."""
import json

import pytest

from minipeek import manifest, plugins, registry


def _model(i, category, mods, uri=None):
    return {"id": i, "rank_score": 1.0, "task": {"category": category, "modalities_in": mods}, "card": {"fits": [], "local": "yes"},
            "identity": {"hub_id": f"hub/{i}"}, "mixpeek_wiring": {"extractors": [], "feature_uris": [uri] if uri else []}}


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    models = [_model("words-model", "embedding", ["text"], "mixpeek://old_text@v1/words_vec"),
              _model("pictures-model", "embedding", ["image", "text"]),
              _model("sound-model", "embedding", ["audio", "text"]),
              {"id": "cut-shots", "task": {"best_at": "shots"}, "function": {"contract": {"reads": ["video"], "writes": {"span": "spans"}, "pieces": True},
                                                                             "params": {"every": 3}, "source": "x", "sha256": "y"}}]
    plugs = [{"name": "keep", "version": "v1", "reads": {}, "writes": {}, "pieces": False},
             {"name": "words_index", "version": "v1", "reads": {"text": "text"}, "writes": {"words_vec": "vector", "chunk": "text"}, "models": ["catalog://words-model"]},
             {"name": "pictures_index", "version": "v2", "reads": {"image": "image", "text": "text"}, "writes": {"embedding": "vector", "other": "vector"},
              "models": ["catalog://pictures-model"]},
             {"name": "sound_index", "version": "v1", "reads": {"video": "video|audio"}, "writes": {"org__sound_small": "vector"},
              "models": ["catalog://sound-model"]},
             {"name": "ask", "version": "v1", "reads": {}, "writes": {}, "parameters": {"prompt": None, "output_schema": None}}]
    f = tmp_path / "models.json"
    f.write_text(json.dumps({"models": models, "plugins": plugs}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    saved = dict(plugins.REGISTRY)
    yield
    plugins.REGISTRY.clear()
    plugins.REGISTRY.update(saved)


def test_the_registry_reads_plugin_records_and_a_model_record_with_code_is_one(catalog):
    by = {(p["name"], p["version"]): p for p in registry.plugins()}
    assert set(by) == {("keep", "v1"), ("words_index", "v1"), ("pictures_index", "v2"), ("ask", "v1"), ("cut_shots", "v1"),
                       ("sound_index", "v1")}
    assert by[("cut_shots", "v1")]["record"] == "cut-shots" and by[("cut_shots", "v1")]["code"]
    assert by[("words_index", "v1")]["reads"] == ["text"] and not by[("words_index", "v1")]["code"]
    assert registry.vector_name(registry.model_of(by[("words_index", "v1")])) == "words_vec"       # the name its vectors already have
    assert registry.vector_name(registry.model_of(by[("pictures_index", "v2")])) == "pictures_model"  # else the model's id


def test_a_record_with_a_model_embeds_through_the_path_that_reads_its_input_and_one_with_neither_stores(catalog):
    words = plugins.register_record("words_index", "v1", registry.plugin("words_index", "v1"))
    pics = plugins.register_record("pictures_index", "v2", registry.plugin("pictures_index", "v2"))
    keep = plugins.register_record("keep", "v1", registry.plugin("keep", "v1"))
    assert (words["base"], words["model"]) == ("text_extractor", "words_vec")
    assert (pics["base"], pics["model"]) == ("image_extractor", "pictures_model")   # a picture model reads words too: the picture path
    assert (keep["base"], keep["model"]) == ("passthrough_extractor", None)
    assert plugins.register_record("ask", "v1", registry.plugin("ask", "v1")) is None  # defined by a prompt: not a stored-fields record


def test_a_record_stores_its_vector_under_the_name_it_writes_not_its_models_id(catalog):
    """A sound record whose model names no address wrote under the model's id (sound_model): no model serves that name,
    and the manifest's own feature_uri (the record's written name) addressed nothing. A face record the same way fell to
    the default face pack."""
    from minipeek import extract

    snd = plugins.register_record("sound_index", "v1", registry.plugin("sound_index", "v1"))
    assert (snd["base"], snd["model"]) == ("audio_fingerprint_extractor", "org__sound_small")
    assert extract.feature_uris({"feature_extractor_name": "sound_index", "version": "v1"}) == [
        "mixpeek://sound_index@v1/org__sound_small"]


def test_a_manifest_names_a_plugin_record_by_its_name_and_export_writes_the_same(catalog):
    got = manifest.declare_extractors([
        {"name": "words_index", "version": "v1", "source": {"marketplace": "words_index"}},
        {"name": "keep", "version": "v1", "source": {"marketplace": "keep"}},
        {"name": "nobody", "version": "v1", "source": {"marketplace": "nobody"}}])
    assert [(n, s) for n, s, _ in got] == [("words_index", "created"), ("keep", "created"), ("nobody", "skipped")]
    out = {d["name"]: d for d in plugins.declared()}
    assert out["words_index"]["source"] == {"marketplace": "words_index"} and out["keep"]["source"] == {"marketplace": "keep"}
    from minipeek import extract

    assert extract.feature_uris({"feature_extractor_name": "words_index", "version": "v1"}) == ["mixpeek://words_index@v1/words_vec"]
    assert extract.feature_uris({"feature_extractor_name": "keep", "version": "v1"}) == []


def test_a_sound_index_named_by_its_vector_finds_the_weights_that_name_stands_for():
    """A plugin record names its vector. The sound path was handed that name where it expects a model id and asked the
    Hub for a model called by the vector's name."""
    from minipeek import audio

    out = audio.output_name(audio.DEFAULT_MODEL)
    assert "/" not in out and audio.model_for(out) == audio.DEFAULT_MODEL
    assert audio.output_name(out) == out and audio.model_for(out) == audio.DEFAULT_MODEL  # naming it by its vector changes nothing
    seen = {}

    def fake(segs, model, sr=48000, normalize=True):
        seen["model"] = model
        import numpy as np
        return np.zeros((len(segs), 4), dtype="float32")

    import numpy as np
    orig_embed, orig_load = audio.embed_windows, audio.load
    audio.embed_windows, audio.load = fake, lambda path, sr, max_sec=None, offset=0.0: np.zeros(sr * 2, dtype="float32")
    try:
        audio.segments("x.wav", {"model": out, "segment_duration_sec": 1, "segment_hop_sec": 1})
    finally:
        audio.embed_windows, audio.load = orig_embed, orig_load
    assert seen["model"] == audio.DEFAULT_MODEL


def test_a_plugin_listed_beside_its_model_record_keeps_that_record(tmp_path, monkeypatch):
    """Mixpeek's catalog lists every plugin in `plugins`, the ones a model record carries the code of included, and
    those rows do not name the model record. Without the link a manifest could not be composed from that catalog."""
    fn = {"contract": {"reads": ["video"], "writes": {"span": "spans"}, "pieces": True}, "params": {}, "source": "x", "sha256": "y"}
    f = tmp_path / "models.json"
    f.write_text(json.dumps({"models": [{"id": "cut-shots", "task": {}, "function": fn}],
                             "plugins": [{"name": "cut_shots", "version": "v1", "code": True, "reads": {"video": "video"},
                                          "writes": {"index": "number"}, "pieces": True}]}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    [p] = registry.plugins()
    assert p["record"] == "cut-shots" and p["writes"] == {"index": "number"}


def test_the_record_that_makes_pictures_of_a_video_is_found_in_mixpeeks_rows(tmp_path, monkeypatch):
    """Mixpeek's row for it writes a picture and its position, with the span unsaid; one that also writes a box or
    words is a detector, and is never taken for it."""
    from minipeek.language import Composer

    def row(name, writes):
        return {"name": name, "version": "v1", "code": True, "reads": {"video": "video"}, "writes": writes, "pieces": True}
    f = tmp_path / "models.json"
    f.write_text(json.dumps({"models": [], "plugins": [row("boxes", {"image": "image", "box": "json", "index": "number"}),
                                                       row("cuts", {"index": "number"}),
                                                       row("pictures", {"image": "image", "index": "number"})]}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(f))
    assert Composer({"lists": {}}).frames["name"] == "pictures"


def test_a_face_model_minipeek_does_not_serve_raises_where_it_stored_the_default_packs_vectors():
    """A face record naming a model minipeek has no files for stored the default pack's vectors under the default's
    name, so a retriever stage naming the record's vector found nothing and nothing said why."""
    from minipeek import extract, faces

    assert faces.output({}) == faces.OUTPUT and faces.output({"model": faces.OUTPUT}) == faces.OUTPUT
    for m in faces.models():
        assert faces.output({"model": m}) == m
    with pytest.raises(ValueError, match="no face model serves"):
        faces.output({"model": "not_a_face_model"})
    with pytest.raises(ValueError, match="no face model serves"):  # at collection create, before any extraction
        extract.feature_uris({"feature_extractor_name": "face_identity_extractor", "parameters": {"model": "not_a_face_model"}})
