"""Every text model explore can pick is searchable from a later process, with real weights. Nightly, not per commit
(.github/workflows/nightly-picks.yml): it downloads each model.

A model explore indexes with must resolve when `minipeek search` opens the namespace in a new process. Three
mismatches of that kind reached users in two days (12-21 to 12-22): a harvested Hub model whose runtime lived only in
explore's memory, a plugin record named after its model record's id, a face model swapped for the default. Unit tests
caught none of them, because each only shows across a process boundary with the real catalog and listing.

For each pick (the built-in text models, every catalog model registry.candidates accepts, and every harvested card
the live listing returns for a few queries): one process builds the namespace the way explore does (its own config,
layers and manifest), a second process opens it and searches, and the note the query is about must come first. Then a
real explore runs on the same notes and its winner is searched from a third process.

Runs only with MINIPEEK_NIGHTLY=1. MINIPEEK_NIGHTLY_ONLY=<id>,<id> limits the picks (to reproduce one).
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("MINIPEEK_NIGHTLY") != "1", reason="nightly: set MINIPEEK_NIGHTLY=1")

NOTES = {"apples.txt": "red apples and pears in a fruit bowl on the kitchen table",
         "car.txt": "a blue sports car driving fast along a coastal road",
         "lake.txt": "green pine trees reflected in a still mountain lake",
         "bread.txt": "fresh sourdough bread cooling on a wire rack in the bakery",
         "rain.txt": "heavy rain and thunder over the city at night",
         "chess.txt": "two players thinking over a chess board in the park"}
QUERIES = {"fruit on a table": "apples.txt", "a fast car": "car.txt", "trees by water": "lake.txt",
           "baked loaf": "bread.txt", "storm in town": "rain.txt"}
# what the listing is asked, the way explore asks it for a text goal (registry.lookup_query)
LISTING_QUERIES = ("find notes", "semantic search over short text", "multilingual text retrieval")


def _run(code: str, env: dict, timeout: int = 1800) -> str:
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True,
                       timeout=timeout)
    assert p.returncode == 0, f"exit {p.returncode}\n{p.stdout[-3000:]}\n{p.stderr[-5000:]}"
    return p.stdout.strip().splitlines()[-1]


def _picks() -> list[tuple[str, dict | None]]:
    """(id, the listing or catalog item explore would read it from; None for a built-in)."""
    from minipeek import explore as ex, registry

    out: dict[str, dict | None] = {k: None for k in ex.BUILTIN_TEXT}
    items = [{"kind": "model", "subject_id": r["id"]} for r in registry.catalog()]
    harvested = 0
    for q in LISTING_QUERIES:
        f = registry.find(registry.lookup_query(q, ["texts"]), kind="model")
        assert f["source"] == "registry", f"the listing did not answer: {f.get('error')}"
        items += f["items"]
    builtin_ids = {ex.TEXT_MODELS[k]["id"] for k in ex.BUILTIN_TEXT}  # a built-in under its catalog id is the built-in
    for it in items:
        for c in registry.candidates([it], "embed:text"):
            if c["id"] not in out and c["id"] not in builtin_ids:
                out[c["id"]] = it
                harvested += it.get("source") == "huggingface"
    only = {x for x in os.environ.get("MINIPEEK_NIGHTLY_ONLY", "").split(",") if x}
    picks = [(k, v) for k, v in out.items() if not only or k in only]
    print(f"{len(picks)} picks, {harvested} harvested from the listing")
    return picks


@pytest.fixture(scope="module")
def notes(tmp_path_factory):
    d = tmp_path_factory.mktemp("notes")
    for name, text in NOTES.items():
        (d / name).write_text(text)
    return d


def _env(home) -> dict:
    return {**os.environ, "MINIPEEK_HOME": str(home), "MINIPEEK_EMBEDDINGS": "auto"}


BUILD = """
import json, sys, time
from minipeek import explore as ex, registry
from minipeek.service import Service
from minipeek.store import Store
pick, item, samples, ns = json.loads({arg!r})
svc = Service(Store())
objs = ex.read_samples(samples)
if item is not None:  # as explore does: the listing's item becomes a candidate, the candidate a text model
    cands = [c for c in registry.candidates([item], "embed:text") if c["id"] == pick]
    assert ex.use_registry_text_models(cands) == [pick], f"explore would not add {{pick}}"
cfg = {{**ex.baseline_config(objs), "text_model": pick}}
variant = {{"id": pick, "layers": ex.layers_for(cfg, objs), "fusion": cfg["fusion"], "hybrid": False, "rerank": False,
           "text_field": ex._text_field(cfg, objs)}}
r = svc.apply_manifest(ex.manifest(ns, objs, variant, 3, "find notes", retriever="search"), mode="upsert")
assert not r.get("failed_count"), r
names = [l["name"] for l in variant["layers"]]
t = time.time()
while time.time() - t < 1500:
    n = svc.ns(ns)
    if all(len(n.rows("collections", c)) for c in names):
        break
    time.sleep(2)
else:
    raise SystemExit(f"no documents in {{names}} after 1500 s")
print(json.dumps(ex.TEXT_MODELS[pick]["uri"]))
"""

SEARCH = """
import json
from minipeek.service import Service
from minipeek.store import Store
ns_name, retr, queries = json.loads({arg!r})
svc = Service(Store())  # a new process: only what the namespace and MINIPEEK_HOME hold
ns = svc.ns(ns_name)
got = {{q: [d.get("source") for d in svc.execute(ns, retr, {{"inputs": {{"query": q}}}})["documents"]] for q in queries}}
print(json.dumps(got))
"""


def _search(home, ns: str, retr: str) -> dict:
    return json.loads(_run(SEARCH.format(arg=json.dumps([ns, retr, list(QUERIES)])), _env(home), 600))


def test_every_model_explore_can_pick_is_searchable_from_a_new_process(notes, tmp_path):
    picks = _picks()
    assert picks, "explore has no text model to pick: the catalog and the listing returned none"
    failed = {}
    for i, (pick, item) in enumerate(picks):
        home, ns = tmp_path / f"h{i}", f"pick-{i}"
        try:
            uri = json.loads(_run(BUILD.format(arg=json.dumps([pick, item, str(notes), ns])), _env(home)))
            got = _search(home, ns, "search")
            hits = sum(1 for q, want in QUERIES.items() if got[q][:1] == [want])
            # a model that embeds for real puts the one matching note first for most of these; a hash or a swapped
            # model does not
            if hits < len(QUERIES) - 1:
                failed[pick] = f"{uri}: {hits}/{len(QUERIES)} first, got {got}"
        except Exception as e:  # noqa: BLE001 - every pick is tried, all failures reported together
            failed[pick] = str(e)[-1500:]
    assert not failed, "\n\n".join(f"{k}: {v}" for k, v in failed.items())


def test_a_real_explore_winner_is_searchable_from_a_new_process(notes, tmp_path):
    home = tmp_path / "explore"
    code = """
    import json
    from minipeek import explore as ex
    from minipeek.service import Service
    from minipeek.store import Store
    samples, examples = json.loads({arg!r})
    rec = ex.explore(Service(Store()), "find notes", samples, examples, name="nightly", max_rounds=2)
    assert rec["status"] == "done", rec.get("error")
    print(json.dumps([rec["namespace"], rec["retriever"], rec.get("winner")]))
    """
    ns, retr, winner = json.loads(_run(code.format(arg=json.dumps(
        [str(notes), [{"query": q, "expect": [s]} for q, s in QUERIES.items()]])), _env(home), 3600))
    got = _search(home, ns, retr)
    assert sum(1 for q, want in QUERIES.items() if got[q][:1] == [want]) >= len(QUERIES) - 1, (winner, got)
