"""source.join: a collection reads keys two sibling branches made, joined per parent document, with no step run on top
of another to carry a key along."""
from minipeek import plugins
from minipeek.service import Service


@plugins.extractor("_said", "v1")
def _said(row, params, ctx):
    return [{"said": f"said {row['n']}"}]


@plugins.extractor("_shown", "v1")
def _shown(row, params, ctx):
    return [{"shown": f"shown {row['n']}"}]


@plugins.extractor("_both", "v1")
def _both(row, params, ctx):
    return [{"both": f"{row.get('said')} + {row.get('shown')}"}]


M = """
namespaces: [{name: jn}]
buckets: [{name: things, namespace: jn, schema: {properties: {n: {type: string}}}}]
collections:
- {name: base, namespace: jn, source: {type: bucket, bucket: things},
   feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: n}]}}
- {name: said, namespace: jn, source: {type: collection, collection: base},
   feature_extractor: {feature_extractor_name: _said, version: v1}}
- {name: shown, namespace: jn, source: {type: collection, collection: base},
   feature_extractor: {feature_extractor_name: _shown, version: v1}}
- {name: both, namespace: jn, source: {type: collection, collection: said, join: [{collection: shown, fields: [shown]}]},
   feature_extractor: {feature_extractor_name: _both, version: v1}}
"""


def test_a_collection_reads_keys_from_two_branches(home):
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("jn")
    svc.create_objects(ns, "things", [{"n": "1"}, {"n": "2"}])
    bt = svc.create_batch(ns, "things", {"auto_submit": True})
    assert bt["status"] == "COMPLETED", bt.get("errors")
    both = sorted(d["both"] for d in ns.rows("collections", ns.find("collections", "both")["collection_id"]))
    assert both == ["said 1 + shown 1", "said 2 + shown 2"]
    said = ns.find("collections", "said")["collection_id"]
    assert ns.find("collections", "both")["source"]["collection_ids"] == [said]  # read from one branch, joined to the other


def test_an_exported_manifest_keeps_the_join(home):
    import yaml

    from minipeek import manifest

    svc = Service()
    assert svc.apply_manifest(M)["success"]
    out = yaml.safe_load(manifest.export(svc, svc.ns("jn"), seed=False))
    src = next(c for c in out["collections"] if c["name"] == "both")["source"]
    assert src["join"] == [{"collection": "shown", "fields": ["shown"]}]
