"""A video that fails extraction costs only itself (MF-5200).

A full e.l.f. apply (801 videos, 2 h 9 m) wrote 0 scenes: one 30.63 s video's last scene ended at the file's end,
frame_at(30.60) read nothing, and the batch dropped the whole collection. Newer ffmpeg also refuses to encode mjpeg
from the limited-range yuv420p most mp4s decode to.
"""

import yaml

import minipeek
from minipeek import media
from conftest import EXAMPLES, make_video


def test_a_frame_at_the_end_of_the_file_steps_back(tmp_path):
    clip = make_video(tmp_path / "end.mp4", ["red", "blue"])
    end = media.duration(str(clip))
    jpeg = media.frame_at(str(clip), end)
    assert jpeg[:2] == b"\xff\xd8"


def test_a_limited_range_mp4_gives_frames(tmp_path):
    clip = make_video(tmp_path / "yuv.mp4", ["green", "white"])  # yuv420p, limited range
    assert media.frame_at(str(clip), 1.0)[:2] == b"\xff\xd8"
    assert all(f[:2] == b"\xff\xd8" for f in media.frames_at(str(clip), [0.5, 3.5]))


def test_a_scene_split_whose_last_scene_ends_at_the_file_end(tmp_path):
    clip = make_video(tmp_path / "scenes.mp4", ["red", "blue", "green"])
    end = media.duration(str(clip))
    cuts = media.scene_cuts(str(clip))
    starts = [0.0, *cuts]
    frames = [media.frame_at(str(clip), t) for t in [*starts, end]]
    assert len(cuts) == 2 and all(f[:2] == b"\xff\xd8" for f in frames)


def test_one_broken_video_is_recorded_and_the_others_are_written(home, videos, tmp_path):
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video at all")
    m = yaml.safe_load((EXAMPLES / "ads.manifest.yaml").read_text())
    m["seed"] = [{"bucket": "ads", "objects": [
        {"blobs": {"video": str(videos[0])}, "asset_id": "A", "title": "Fifty percent off your first box"},
        {"blobs": {"video": str(broken)}, "asset_id": "X", "title": "This one is broken"},
        {"blobs": {"video": str(videos[1])}, "asset_id": "B", "title": "How my dog got her energy back, her story"}]}]
    r = minipeek.local().apply_manifest(yaml.safe_dump(m, sort_keys=False))
    (b,) = [x for x in r["seed_batches"] if not x["bucket"].endswith("-labels")]
    assert b["status"] == "COMPLETED_WITH_ERRORS", b
    assert b["documents_written"].get("ad_scenes") == 5  # A's 2 and B's 3, as without the broken one
    failed = [e for e in b["errors"] if e.get("object_id")]
    assert failed and all("error" in e for e in failed)
