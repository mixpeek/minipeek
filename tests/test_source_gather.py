"""source.gather: a step that reads the whole script of one file (sections, beats) had no collection to read, because
the transcription and on-screen text steps write one document per line and a collection reads one source row. A
gather folds a pieces collection back onto its file, the pieces in order under one list field."""
import pytest
import yaml

from minipeek import manifest, plugins
from minipeek.service import ApiError, Service, gather_config


@plugins.extractor("_lines", "v1")
def _lines(row, params, ctx):  # one document per line, given out of order
    n = int(row["n"])
    return [{"text": f"line {i} of {n}", "start_time": float(i), "end_time": i + 1.0} for i in reversed(range(n))]


@plugins.extractor("_script", "v1")
def _script(row, params, ctx):
    return [{"script": " / ".join(x["text"] for x in row["lines"]), "lines_seen": len(row["lines"])}]


M = """
namespaces: [{name: ga}]
buckets: [{name: ads, namespace: ga, schema: {properties: {n: {type: string}}}}]
collections:
- {name: base, namespace: ga, source: {type: bucket, bucket: ads},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: n}]}}
- {name: lines, namespace: ga, source: {type: collection, collection: base},
   feature_extractor: {feature_extractor_name: _lines, version: v1}}
- {name: script, namespace: ga, source: {type: collection, collection: lines, gather: {as: lines, fields: [text, start_time]}},
   feature_extractor: {feature_extractor_name: _script, version: v1}}
"""


def test_a_gather_gives_one_row_per_file_with_its_pieces_in_order(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("ga")
    svc.create_objects(ns, "ads", [{"n": "3"}, {"n": "2"}])
    bt = svc.create_batch(ns, "ads", {"auto_submit": True})
    assert bt["status"] == "COMPLETED", bt.get("errors")
    docs = ns.rows("collections", ns.find("collections", "script")["collection_id"])
    assert sorted(d["script"] for d in docs) == ["line 0 of 2 / line 1 of 2", "line 0 of 3 / line 1 of 3 / line 2 of 3"]
    roots = {d["root_object_id"] for d in ns.rows("collections", ns.find("collections", "lines")["collection_id"])}
    assert {d["root_object_id"] for d in docs} == roots and len(docs) == 2    # one per file, on the file's root
    assert all(d.get("start_time") is None for d in docs)                     # no single line's span on the file
    out = yaml.safe_load(manifest.export(svc, ns, seed=False))               # the export keeps the gather
    src = next(c for c in out["collections"] if c["name"] == "script")["source"]
    assert src["gather"] == {"by": "root_object_id", "as": "lines", "fields": ["text", "start_time"], "order_by": "start_time"}


@pytest.mark.parametrize("bad, says", [({"by": "shot"}, "root_object_id"), ({"as": "a b"}, "field name"),
                                       ({"group": 1}, "unknown"), ({"fields": "text"}, "list")])
def test_a_gather_says_what_it_takes(bad, says):
    with pytest.raises(ApiError, match=says):
        gather_config(bad)
