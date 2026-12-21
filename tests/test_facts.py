"""minipeek facts: a key read by decoding the file, and measure scoring an extractor against it."""
import json
import shutil
import subprocess

import pytest

from minipeek import cli, facts, measure

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs the decoder")


def _clip(path, w, h, rate, seconds, rotate=None, sar=None):
    args = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={w}x{h}:rate={rate}:duration={seconds}"]
    if sar:
        args += ["-vf", f"setsar={sar}"]
    subprocess.run(args + ["-pix_fmt", "yuv420p", str(path), "-y"], check=True)
    if rotate is None:
        return path
    out = path.with_name("r" + path.name)
    new = subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", str(rotate), "-i", str(path), "-c", "copy", str(out), "-y"])
    if new.returncode:  # a decoder older than 6.1 sets rotation as stream metadata
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-c", "copy", "-metadata:s:v:0", f"rotate={rotate}",
                        str(out), "-y"], check=True)
    return out


def test_facts_are_what_a_player_shows(tmp_path):
    plain = facts.read(_clip(tmp_path / "a.mp4", 320, 240, 25, 2))
    assert plain["values"] == {"duration_seconds": 2.0, "width_pixels": 320, "height_pixels": 240}
    assert plain["within"]["duration_seconds"] == 0.02
    turned = facts.read(_clip(tmp_path / "b.mp4", 320, 240, 25, 1, rotate=90))
    assert (turned["values"]["width_pixels"], turned["values"]["height_pixels"]) == (240, 320)
    wide = facts.read(_clip(tmp_path / "c.mp4", 320, 240, 25, 1, sar="2/1"))
    assert wide["values"]["width_pixels"] == 640


def test_key_scores_a_reader_and_is_never_rewritten(tmp_path):
    clips = [_clip(tmp_path / f"{i}.mp4", 160, 120, 30, 1 + i) for i in range(2)]
    k = tmp_path / "k.yaml"
    assert cli.main(["facts", *map(str, clips), "--key", str(k), "--dataset", "d"]) == 0
    key = measure.load_key(str(k))
    assert key["truth"] == "source"
    assert json.loads((tmp_path / "k.yaml.sources.json").read_text()).keys() == {"0", "1"}
    right = {o: {"values": dict(v["values"])} for o, v in key["objects"].items()}
    right["0"]["values"]["duration_seconds"] += 0.01  # inside half a frame at 30 a second
    assert measure.score(key, right)["measures"]["value_accuracy"] == 1.0
    right["1"]["values"]["duration_seconds"] += 0.034  # a whole frame out
    got = measure.score(key, right)
    assert got["measures"]["value_accuracy"] < 1.0 and got["per_object"]["0"]["value_accuracy"] == 1.0
    with pytest.raises(SystemExit):
        cli.main(["facts", *map(str, clips), "--key", str(k), "--dataset", "d"])
