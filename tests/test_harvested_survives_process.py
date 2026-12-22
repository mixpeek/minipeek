"""explore can pick a Hub model the registry listing harvested (a card with source huggingface), which is not in the
catalog. The namespace it saves declares that model with source.huggingface; a later process (minipeek search)
re-declares it from the namespace (Service.ns) and had only the catalog to look in, so the model was never
registered and search answered 422 "no model serves '<the index Mixpeek names>'". The harvested runtime is now kept
under MINIPEEK_HOME and found again."""
import json

from minipeek import embed, manifest, plugins, registry

REPO, COMMIT = "someone/words-model", "17997f24" + "0" * 32
CARD = {"kind": "model", "subject_id": "words-model", "source": "huggingface",
        "runtime": {"hf_repo": REPO, "commit": COMMIT, "onnx_files": ["onnx/model.onnx"], "tokenizer": "tokenizer.json",
                    "pooling": "mean", "fits": "embed:text", "max_tokens": 384}}


def test_a_harvested_model_explore_picked_resolves_at_search_in_a_new_process(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    cat = tmp_path / "models.json"
    cat.write_text(json.dumps({"models": [], "plugins": []}))  # the model is in no catalog
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(cat))
    saved = dict(plugins.REGISTRY)
    try:
        # explore's process: the listing's card becomes a candidate
        [c] = registry.candidates([CARD], "embed:text")
        ex = c["extractor"].split("@")[0]
        out = plugins.cloud_index_name(c["hub_id"], c["hub_revision"])
        # a new process: nothing harvested in memory, no plugin registered
        registry.HARVESTED.clear()
        plugins.REGISTRY.pop(f"{ex}@v1", None)
        got = manifest.declare_extractors([{"name": ex, "version": "v1",
                                            "source": {"huggingface": {"repo": REPO, "revision": COMMIT}}}])
        assert [(n, s) for n, s, _ in got] == [(ex, "created")], got
        name, ver, key = embed.parse_uri(f"mixpeek://{ex}@v1/{out}")
        assert key in embed.MODELS  # search embeds the query with the model explore indexed with
    finally:
        plugins.REGISTRY.clear()
        plugins.REGISTRY.update(saved)
