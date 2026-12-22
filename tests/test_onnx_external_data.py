"""A model exported with its weights in a file apart (model.onnx + model.onnx_data) loads from the Hub cache, where
each file is a symlink into a blobs folder. onnxruntime refuses external data that resolves outside the model's folder,
so such a model could be picked by explore and never load (nightly-picks, 12-22). embed._real_files gives the session
a folder holding real files."""
import os

from minipeek import embed


def _cache(tmp_path):
    blobs, snap = tmp_path / "blobs", tmp_path / "snapshots" / "abc" / "onnx"
    blobs.mkdir()
    snap.mkdir(parents=True)
    for name, data in (("model.onnx", b"graph"), ("model.onnx_data", b"weights" * 10), ("other.onnx", b"x")):
        (blobs / name.replace(".", "_")).write_bytes(data)
        os.symlink(blobs / name.replace(".", "_"), snap / name)
    return snap / "model.onnx"


def test_a_symlinked_model_and_its_external_data_load_from_a_folder_of_real_files(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    got = embed._real_files(str(_cache(tmp_path)))
    d = os.path.dirname(got)
    assert got.startswith(str(tmp_path / "home")) and os.path.basename(got) == "model.onnx"
    assert sorted(os.listdir(d)) == ["model.onnx", "model.onnx_data"]  # the model's own files, not the folder's others
    assert not any(os.path.islink(os.path.join(d, f)) for f in os.listdir(d))
    assert open(os.path.join(d, "model.onnx_data"), "rb").read() == b"weights" * 10


def test_a_model_with_no_external_data_is_used_where_it_is(tmp_path, monkeypatch):
    monkeypatch.setenv("MINIPEEK_HOME", str(tmp_path / "home"))
    f = tmp_path / "model.onnx"
    f.write_bytes(b"graph")
    assert embed._real_files(str(f)) == str(f)


def test_the_weights_kept_apart_are_fetched_beside_the_model(monkeypatch, tmp_path):
    """A card lists onnx/model.onnx only; its weights in onnx/model.onnx_data must come down too. A model that names no
    data file asks for nothing (no call per load)."""
    apart, whole = tmp_path / "apart.onnx", tmp_path / "whole.onnx"
    apart.write_bytes(b"graph ... location\x12\x0fmodel.onnx_data ...")
    whole.write_bytes(b"graph with its own weights")
    fetched = []

    def hub(repo, f):
        fetched.append(f)
        return f"/cache/{f}"

    monkeypatch.setattr(embed, "_hub", hub)
    assert embed._external_data("org/model", "onnx/model.onnx", str(apart)) == "/cache/onnx/model.onnx_data"
    assert embed._external_data("org/model", "onnx/model.onnx", str(whole)) is None
    assert embed._external_data("org/model", "tokenizer.json", str(apart)) is None
    assert fetched == ["onnx/model.onnx_data"]
