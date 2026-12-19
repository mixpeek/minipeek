"""A registry function runs its rows side by side. A row that runs out of memory beside the others runs again by
itself, so the number of rows run at once never decides whether a build finishes; any other error is still raised."""
import threading

import pytest

from minipeek import extract

COLL = {"collection_id": "col_x", "collection_name": "level"}
FE = {"feature_extractor_name": "a_function", "parameters": {}}


def rows(n):
    return [{"object_id": f"obj_{i}", "n": i} for i in range(n)]


def test_a_row_that_ran_out_of_memory_beside_others_runs_again_alone():
    seen, lock = {}, threading.Lock()

    def fn(row, params, ctx):
        with lock:
            seen[row["n"]] = seen.get(row["n"], 0) + 1
            again = seen[row["n"]] > 1
        if row["n"] in (2, 4) and not again:
            raise RuntimeError("the function failed: CUDA out of memory. Tried to allocate 1.54 GiB")
        return {"n_out": row["n"]}

    docs = extract._python_plugin({"card": "a-record", "fn": fn, "vectors": {}}, FE, COLL, rows(6), False)
    assert [d["n_out"] for d in docs] == [0, 1, 2, 3, 4, 5]
    assert seen[2] == 2 and seen[4] == 2 and seen[3] == 1


def test_a_row_that_is_out_of_memory_alone_too_fails():
    def fn(row, params, ctx):
        if row["n"] == 1:
            raise RuntimeError("out of memory")
        return {"n_out": row["n"]}

    with pytest.raises(RuntimeError, match="out of memory"):
        extract._python_plugin({"card": "a-record", "fn": fn, "vectors": {}}, FE, COLL, rows(3), False)


def test_any_other_error_is_raised_at_once():
    def fn(row, params, ctx):
        if row["n"] == 1:
            raise ValueError("the file is not a video")
        return {"n_out": row["n"]}

    with pytest.raises(ValueError, match="not a video"):
        extract._python_plugin({"card": "a-record", "fn": fn, "vectors": {}}, FE, COLL, rows(3), False)
