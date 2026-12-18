"""A face pack whose archive unpacks into a folder of its own name is put where the library looks for it."""
import os

from minipeek import defaults, faces


def test_a_pack_nested_in_its_own_folder_is_flattened(tmp_path, monkeypatch):
    local = dict(defaults.data())
    monkeypatch.setattr(defaults, "data", lambda: {**local, "faces": {**local["faces"], "models_dir": str(tmp_path)}})
    inner = tmp_path / "pack" / "pack"
    inner.mkdir(parents=True)
    (inner / "a.onnx").write_bytes(b"1")
    assert faces._flatten("pack") is True
    assert os.path.exists(tmp_path / "pack" / "a.onnx")
    assert faces._flatten("pack") is False  # nothing left to move
    assert faces._flatten("absent") is False
