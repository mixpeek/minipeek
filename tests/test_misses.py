"""`minipeek misses`: a score says how many spans were wrong; this says how."""
import yaml

from minipeek import measure, misses


def span(a, b, label):
    return {"start": float(a), "end": float(b), "label": label}


def test_each_kind_of_miss_is_named(tmp_path):
    key = {"dataset": "clips", "version": 1, "truth": "person", "test": None, "iou": 0.5, "objects": {
        "right": {"length": 10.0, "spans": [span(0, 10, "body")]},
        "relabelled": {"length": 10.0, "spans": [span(0, 10, "body")]},
        "merged": {"length": 30.0, "spans": [span(0, 10, "body"), span(10, 20, "body"), span(20, 30, "close")]},
        "split": {"length": 12.0, "spans": [span(0, 12, "body")]},
        "edge": {"length": 20.0, "spans": [span(0, 6, "intro"), span(6, 20, "body")]},
        "absent": {"length": 10.0, "spans": [span(0, 4, "intro")]}}}
    (tmp_path / "k.yaml").write_text(yaml.safe_dump(key))
    k = measure.load_key(tmp_path / "k.yaml")
    preds = {"right": {"spans": [span(0, 10, "body")]},
             "relabelled": {"spans": [span(0, 10, "close")]},
             "merged": {"spans": [span(0, 20, "body"), span(20, 30, "close")]},
             "split": {"spans": [span(0, 5, "body"), span(5, 9, "body"), span(9, 12, "body")]},
             "edge": {"spans": [span(0, 14, "intro"), span(14, 20, "body")]},
             "absent": {"spans": [span(5, 10, "body")]}}
    r = misses.breakdown(k, preds, "all", {"merged": "long", "edge": "long", "right": "short"})
    assert r["key_spans"] == 9 and r["right"] == 3 and r["wrong_label"] == 1 and r["merged"] == 1, r
    assert r["split"] == 1 and r["boundary"] == 2 and r["missing"] == 1 and r["most_common_miss"] == "boundary"
    assert r["labels_given_instead"] == {"body -> close": 1} and r["extra_in_unlabelled_time"] == 1
    assert r["by_label"]["body"]["merged"] == 1 and r["by_slice"]["long"]["key_spans"] == 5
    text = misses.words(r)
    assert "merged" in text and "slice long" in text and "extra predicted spans" in text
