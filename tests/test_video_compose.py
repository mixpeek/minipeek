"""video_compose (Mixpeek's query-time creation design): pieces join at three levels with one bill of materials; a
collection of cuts renders; llm_enrich scope: all joins a retriever's ordered results into one document and can
persist it."""
import shutil
import subprocess

import pytest

from minipeek import compose as cx
from minipeek.service import Service
from minipeek.video_compose import run

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def _clip(path, color, sec=2, size="160x120", r=10):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:s={size}:d={sec}:r={r}",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return str(path)


def test_levels_and_refusals(tmp_path, home):
    a, b = _clip(tmp_path / "a.mp4", "red"), _clip(tmp_path / "b.mp4", "blue")
    w = _clip(tmp_path / "w.mp4", "green", size="320x180", r=25)
    pl = run([{"source": a, "id": "d1"}, {"source": b, "id": "d2"}], {"level": "playlist"})
    assert pl["file"] is None and [p["id"] for p in pl["pieces"]] == ["d1", "d2"] and pl["duration"] == pytest.approx(4, abs=0.1)
    cp = run([{"source": a, "id": "d1"}, {"source": b, "id": "d2"}], {})
    assert cp["level"] == "copy" and cp["file_duration"] == pytest.approx(4, abs=0.2)
    assert [p["out_start"] for p in cp["pieces"]] == [p["out_start"] for p in pl["pieces"]]
    re = run([{"source": a, "start": 0.5, "end": 1.5, "id": "d1"}, {"source": w, "id": "d3"}], {"width": 160, "height": 120})
    assert re["level"] == "reencode" and (re["width"], re["height"]) == (160, 120) and re["file_duration"] == pytest.approx(3, abs=0.3)
    for bad in ([], [{"source": a, "start": 2, "end": 1}], [{"source": str(tmp_path / "nope.mp4")}]):
        with pytest.raises(cx.ComposeError):
            run(bad, {})


M = """version: '1.0'
namespaces: [{name: vc}]
buckets: [{name: cuts, namespace: vc, schema: {properties: {pieces: {type: json}, clip: {type: string}}}}]
collections:
- {name: renders, namespace: vc, source: {type: bucket, bucket: cuts}, feature_extractor: {feature_extractor_name: video_compose, version: v1, input_mappings: {pieces: pieces}, parameters: {level: auto}}}
- {name: clips, namespace: vc, source: {type: bucket, bucket: cuts}, feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1, field_passthrough: [{source_path: clip, target_path: video_segment_url}]}}
- {name: supercuts, namespace: vc, source: {type: bucket, bucket: cuts}, feature_extractor: {feature_extractor_name: passthrough_extractor, version: v1}}
retrievers:
- {name: reel, namespace: vc, collections: [clips], input_schema: {q: {type: text}}, stages: [
   {stage_name: all, stage_id: attribute_filter, stage_type: filter, parameters: {field: video_segment_url, operator: exists, value: true}},
   {stage_name: join, stage_id: llm_enrich, stage_type: apply, parameters: {feature_uri: "mixpeek://video_compose@v1/compose", scope: all, persist: supercuts, output_field: composed}}]}
"""


def test_batch_and_scope_all(tmp_path, home):
    a, b = _clip(tmp_path / "a.mp4", "red"), _clip(tmp_path / "b.mp4", "blue")
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("vc")
    svc.create_objects(ns, "cuts", [{"pieces": [{"source": a, "id": "x"}, {"source": b, "id": "y"}]}, {"clip": a}, {"clip": b}])
    batch = svc.create_batch(ns, "cuts", {"auto_submit": True})
    renders = ns.rows("collections", ns.find("collections", "renders")["collection_id"])
    # the two rows with no pieces made no document, and the batch says so
    errors = ns.batches[batch["batch_id"]]["errors"]
    assert len(errors) == 2 and all("video_compose" in e["error"] for e in errors), errors
    assert len(renders) == 1 and renders[0]["level"] == "copy" and [p["id"] for p in renders[0]["bill_of_materials"]] == ["x", "y"]
    out = svc.execute(ns, "reel", {"inputs": {"q": "x"}})
    assert len(out["documents"]) == 1
    doc = out["documents"][0]
    assert doc["composed"]["level"] == "copy" and len(doc["composed"]["pieces"]) == 2 and doc["video_url"]
    kept = ns.rows("collections", ns.find("collections", "supercuts")["collection_id"])
    assert any(d.get("composed") and d["_internal"]["lineage"]["pieces"] == doc["source_document_ids"] for d in kept)


def test_a_collection_that_asks_for_the_director_says_it_is_not_here(home):
    """creative-remix's ad: minipeek ignored director, wrote a document with no video and called the batch COMPLETED."""
    svc = Service()
    assert svc.apply_manifest(M.replace("{level: auto}", "{level: reencode, width: 160, height: 120, director: {model: m}}")
                              .replace("vc", "vd"))["success"]
    ns = svc.ns("vd")
    svc.create_objects(ns, "cuts", [{"pieces": [{"source": "a.mp4", "id": "x"}]}])
    batch = ns.batches[svc.create_batch(ns, "cuts", {"auto_submit": True})["batch_id"]]
    assert ns.rows("collections", ns.find("collections", "renders")["collection_id"]) == []
    assert batch["status"] == "COMPLETED_WITH_ERRORS" and "director step is not available" in batch["errors"][0]["error"]
