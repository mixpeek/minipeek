"""minipeek.measure: the key, the cut score, and that each candidate is planned on its own."""
import yaml

from minipeek import measure as ms
from minipeek.resolve import CLIP, Fn, Planner, llm_functions


def test_cut_f1_matches_one_to_one_within_tolerance():
    gold = {"a": [(0, 2), (2, 5), (5, 9)]}  # cuts at 2 and 5
    assert ms.cut_f1({"a": [(0, 2.3), (2.3, 9)]}, gold, 0.5)["f1"] == round(2 * 1.0 * 0.5 / 1.5, 3)
    assert ms.cut_f1({"a": [(0, 3), (3, 9)]}, gold, 0.5)["f1"] == 0.0  # 3 is 1 s from both cuts
    # two predicted cuts near one key cut count once
    s = ms.cut_f1({"a": [(0, 1.9), (1.9, 2.1), (2.1, 9)]}, {"a": [(0, 2), (2, 9)]}, 0.5)
    assert (s["cuts"], s["key_cuts"], s["precision"]) == (2, 1, 0.5)


def test_load_keys_filters_and_reads_both_span_shapes(tmp_path):
    (tmp_path / "truth.yaml").write_text(yaml.safe_dump({"ads": {
        "x": {"confidence": "high", "scenes": [[0, 1], [1, 3]], "beats": [{"start": 0, "end": 2}, {"start": 2, "end": 3}]},
        "y": {"confidence": "low", "scenes": [[0, 3]]}}}))
    (tmp_path / "keys.yaml").write_text(yaml.safe_dump({"file": "truth.yaml", "objects": "ads", "match": "asset_id",
                                                        "only": {"confidence": ["high"]}, "targets": {"scene": {"spans": "scenes"}}}))
    k = ms.load_keys(str(tmp_path / "keys.yaml"))
    assert list(k["entries"]) == ["x"]
    assert ms._spans(k["entries"]["x"]["scenes"]) == [(0.0, 1.0), (1.0, 3.0)]
    assert ms._spans(k["entries"]["x"]["beats"]) == [(0.0, 2.0), (2.0, 3.0)]


def test_each_candidate_is_planned_without_its_rivals(tmp_path):
    (tmp_path / "f.yaml").write_text(yaml.safe_dump({"llm_functions": [{
        "name": "llm_scenes", "reads": ["video"], "prompt": "cuts",
        "output_schema": {"type": "object", "properties": {"scene_spans": {"type": "array", "items": {
            "type": "object", "properties": {"start": {"type": "number"}, "end": {"type": "number"}}}}}},
        "pieces": {"from": "scene_spans", "level": "scene"}}]}))
    fns = [Fn("mm_scenes", "makes", ["video"], dict(CLIP), "scene", "multimodal_extractor")]
    fns += llm_functions(yaml.safe_load((tmp_path / "f.yaml").read_text()))
    makers = ms.candidates(fns, "scene")
    assert {"mm_scenes", "scene_clips"} <= {f.name for f in makers}
    for fn in makers:
        P = Planner([f for f in fns if not (f.kind == "makes" and f.level == "scene" and f is not fn)])
        P.expand()
        steps, _, unmet = P.plan(["scene"])
        assert not unmet and steps[-1].fn is fn
