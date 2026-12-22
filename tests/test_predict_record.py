"""No command ran a record over the held-out objects: every held-out read behind a published score.yaml came from a
script outside minipeek. `minipeek predict --record DIR --key K --split heldout` makes it, in the record's own
environment, and a second run is the rerun."""
import json
from types import SimpleNamespace

from minipeek import fit
from test_author import HELD, LEVELS, home, key, record  # noqa: F401


def test_a_record_predicts_the_heldout_split_and_runs_again_the_same(tmp_path, key, home, capsys):  # noqa: F811
    rec = record(tmp_path / "rec", 5)
    outs = []
    for n in (1, 2):
        out = tmp_path / f"held{n}.json"
        a = SimpleNamespace(model=None, record=str(rec), key=str(key), split="heldout", media=None, params=None,
                            out=str(out), home=str(home))
        assert fit.main_predict(a) == 0, capsys.readouterr().err
        outs.append(json.loads(out.read_text()))
    assert sorted(outs[0]) == sorted(HELD) and outs[0] == outs[1]
    assert all(outs[0][h]["values"]["loud"] == (LEVELS[h] > 5) for h in HELD)


def test_predict_names_one_source(tmp_path, key, capsys):  # noqa: F811
    a = SimpleNamespace(model="m@v1", record="r", key=str(key), split="heldout", media=None, params=None, out=None, home=None)
    assert fit.main_predict(a) == 2 and "one of" in capsys.readouterr().err
