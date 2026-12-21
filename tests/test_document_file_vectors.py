"""The file a registry function reads from a document of another collection, by the cases Mixpeek's server answers
too: tests/data/document_file_vectors.json is the same file its tests load (its rule: shared/plugins/records.py
document_file). A change to the rule changes that file on both sides.

The vectors carry bucket addresses. A file here is a local path, so each address becomes an empty local file and
"holds an address" is read as "holds a non-empty string" (cards._held).
"""
import json
from pathlib import Path

import pytest

from minipeek import cards, declared

VECTORS = json.loads((Path(__file__).parent / "data" / "document_file_vectors.json").read_text())
# cases minipeek cannot answer, each with its reason; none today (a collection's input_mappings are read)
NOT_APPLICABLE: dict = {}


def _local(case: dict, folder: Path) -> dict:
    row = {}
    for field, value in case["document"].items():
        if isinstance(value, str) and "://" in value:
            path = folder / f"{field}__{value.rsplit('/', 1)[-1]}"  # one file a field, so a path names its field
            path.write_bytes(b"")
            value = str(path)
        row[field] = value
    return row


def test_the_file_fields_are_the_ones_the_vectors_name():
    ff = declared.file_fields()
    assert ff["by_type"] == VECTORS["file_field"] and ff["root"] == VECTORS["root_field"]


@pytest.mark.parametrize("case", VECTORS["cases"], ids=[c["name"] for c in VECTORS["cases"]])
def test_a_function_reads_the_field_the_vectors_expect(case, tmp_path):
    if case["name"] in NOT_APPLICABLE:
        pytest.skip(NOT_APPLICABLE[case["name"]])
    row, expect = _local(case, tmp_path), case["expect"]
    if "missing" in expect:
        with pytest.raises(cards.MappedFileMissing) as refused:
            cards._span(row, case["reads"], case["mapping"], case["source_writes"])
        assert refused.value.field == expect["missing"] and repr(expect["missing"]) in str(refused.value)
        return
    assert cards.document_file(row, case["reads"], case["mapping"], case["source_writes"]) == (expect["field"], expect["type"])
    # and the path a function is handed is that field's file
    path = cards._span(row, case["reads"], case["mapping"], case["source_writes"])[0]
    assert path == row[expect["field"]]


@pytest.mark.parametrize("case", [c for c in VECTORS["cases"] if "field" in c["expect"]],
                         ids=[c["name"] for c in VECTORS["cases"] if "field" in c["expect"]])
def test_a_registry_functions_unnamed_reads_choose_the_same_field(case, tmp_path):
    """A registry function lists its reads with no names (["video|audio"]): each type it accepts stands as its name."""
    if list(case["reads"]) != [next(iter(case["reads"].values())).split("|")[0]]:
        pytest.skip("this case turns on a read's name, which an unnamed read does not have")
    row = _local(case, tmp_path)
    got = cards.document_file(row, list(case["reads"].values()), case["mapping"], case["source_writes"])
    assert got == (case["expect"]["field"], case["expect"]["type"])


def _coll(cid, name, source=None, mappings=None):
    fe = {"feature_extractor_name": name, "version": "v1", **({"input_mappings": mappings} if mappings else {})}
    return {"collection_id": cid, "feature_extractor": fe,
            "source": {"type": "collection", "collection_ids": source} if source else {"type": "bucket", "bucket_ids": ["b"]}}


def test_source_writes_is_the_nearest_record_above_through_collections_that_only_store(monkeypatch):
    from minipeek import plugins

    monkeypatch.setitem(plugins.REGISTRY, "stems@v1", {"kind": "python", "card": "a-record",
                                                       "writes": {"stem": "text", "audio": "audio"}})
    monkeypatch.setattr(declared, "_record", lambda name, version: None)
    colls = [_coll("c_up", "passthrough_extractor"), _coll("c_stems", "stems", ["c_up"]),
             _coll("c_kept", "passthrough_extractor", ["c_stems"]), _coll("c_kept2", "passthrough_extractor", ["c_kept"]),
             _coll("c_two", "passthrough_extractor", ["c_stems", "c_up"]), _coll("c_built_in", "some_built_in", ["c_stems"])]
    assert cards.source_writes("c_stems", colls) == {"stem": "text", "audio": "audio"}
    assert cards.source_writes("c_kept2", colls) == {"stem": "text", "audio": "audio"}  # two stores-only levels below
    assert cards.source_writes("c_up", colls) == {}        # nothing above but a bucket
    assert cards.source_writes("c_two", colls) == {}       # more than one source ends the walk
    assert cards.source_writes("c_built_in", colls) == {}  # an extractor that is no record wrote no file of its own
    assert cards.source_writes(None, colls) == {} and cards.source_writes("c_gone", colls) == {}


def test_a_registered_function_is_handed_the_file_the_rule_chooses(monkeypatch, tmp_path):
    """The whole path a collection's run takes: the row's collection, its record's writes, then the file."""
    import hashlib
    import sys
    from types import SimpleNamespace

    from minipeek import plugins

    src = "def run(item, params):\n    return [{'text': item['path']}]\n"
    fn = {"contract": {"reads": ["video|audio"], "writes": {"text": "text"}, "pieces": False}, "requirements": ["x==1"],
          "tools": [], "params": {}, "source": src, "sha256": hashlib.sha256(src.encode()).hexdigest()}
    (tmp_path / "models.json").write_text(json.dumps({"models": [{"id": "hear-a", "task": {"best_at": "listening"}, "function": fn}]}))
    monkeypatch.setenv("MINIPEEK_REGISTRY_CATALOG", str(tmp_path / "models.json"))
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(cards, "environment", lambda fn: sys.executable)
    monkeypatch.setitem(plugins.REGISTRY, "stems@v1", {"kind": "python", "card": "a-record", "writes": {"audio": "audio"}})
    video, sound, clip = tmp_path / "v.dat", tmp_path / "s.wav", tmp_path / "c.dat"
    for f in (video, sound, clip):
        f.write_bytes(b"")
    colls = [_coll("c_up", "passthrough_extractor"), _coll("c_stems", "stems", ["c_up"]),
             _coll("c_kept", "passthrough_extractor", ["c_stems"])]
    run = cards.register_card("hear", "v1", "hear-a")["fn"]
    try:
        def read(cid, reader, **more):
            row = {"collection_id": cid, "video": str(video), "audio_url": str(sound), **more}
            return [d["text"] for d in run(row, {}, SimpleNamespace(collection=reader, collections=colls))]

        plain = _coll("c_hear", "hear", ["c_kept"])
        assert read("c_kept", plain) == [str(sound)]  # its own record, two levels up, wrote the sound
        assert read("c_up", plain) == [str(video)]    # no record above wrote the sound it carries
        mapped = _coll("c_hear", "hear", ["c_kept"], {"video": "clip"})
        assert read("c_kept", mapped, clip=str(clip)) == [str(clip)]
        with pytest.raises(cards.MappedFileMissing, match="'clip'"):
            read("c_kept", mapped)
    finally:
        plugins.REGISTRY.pop("hear@v1", None)
