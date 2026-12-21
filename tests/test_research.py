"""research: arXiv and Hugging Face Hub results as plain dicts, from the CLI and from MCP. No network: every response
here is recorded inline."""
import io
import json
import sys

import pytest

from minipeek import cli, research

ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>arXiv Query: search_query=all:shot AND all:boundary</title>
  <entry>
    <id>http://arxiv.org/abs/2101.00001v2</id>
    <updated>2021-02-03T10:00:00Z</updated>
    <published>2021-01-01T09:00:00Z</published>
    <title>Fast Shot Boundary
      Detection</title>
    <summary>  We find cuts
      in video quickly. </summary>
    <author><name>Ada One</name></author>
    <author><name>Bo Two</name></author>
    <link href="http://arxiv.org/abs/2101.00001v2" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2101.00001v2" rel="related" type="application/pdf"/>
    <arxiv:primary_category term="cs.CV" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.CV" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.MM" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>"""

ATOM_ERROR = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><id>http://arxiv.org/api/errors#incorrect_id_format</id><title>Error</title>
  <summary>incorrect id format</summary></entry>
</feed>"""

MODELS = [{"id": "org/model-a", "pipeline_tag": "image-classification", "library_name": "transformers", "downloads": 1200,
           "likes": 7, "tags": ["transformers", "license:apache-2.0"], "createdAt": "2024-01-01T00:00:00.000Z"},
          {"modelId": "org/model-b", "downloads": 3, "likes": 0, "tags": []}]

DATASETS = [{"id": "org/data-a", "downloads": 50, "likes": 2, "description": "Cuts in\n short videos.",
             "tags": ["license:cc-by-4.0", "size_categories:1K<n<10K", "task_categories:video-classification"],
             "cardData": {"license": "cc-by-4.0"}, "lastModified": "2024-05-01T00:00:00.000Z"},
            {"id": "org/data-b", "downloads": 9, "likes": 0, "tags": ["license:cc-by-nc-4.0", "size_categories:n<1K"]},
            {"id": "org/data-c", "downloads": 1, "likes": 0, "tags": [], "cardData": {"license": ["mit"]}}]


class _Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


@pytest.fixture()
def web(monkeypatch):
    """urlopen answers from recorded bodies by URL; the Hub client is hidden so urllib is used."""
    seen = []
    bodies = {"export.arxiv.org": ATOM, "/api/models": json.dumps(MODELS), "/api/datasets": json.dumps(DATASETS)}

    def urlopen(req, timeout=None):
        url = req.full_url
        seen.append((url, req.get_header("User-agent"), timeout))
        body = next(b for k, b in bodies.items() if k in url)
        return _Reply(body.encode())

    monkeypatch.setattr(research.urllib.request, "urlopen", urlopen)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    return {"seen": seen, "bodies": bodies}


def test_arxiv_atom_is_read_into_plain_dicts(web):
    [p] = research.papers("shot boundary", n=3)
    assert p["id"] == "2101.00001v2" and p["title"] == "Fast Shot Boundary Detection"
    assert p["summary"] == "We find cuts in video quickly." and p["authors"] == ["Ada One", "Bo Two"]
    assert p["url"] == "http://arxiv.org/abs/2101.00001v2" and p["pdf"] == "http://arxiv.org/pdf/2101.00001v2"
    assert p["category"] == "cs.CV" and p["categories"] == ["cs.CV", "cs.MM"] and p["published"].startswith("2021-01-01")
    url, agent, timeout = web["seen"][0]
    assert "max_results=3" in url and "all%3Ashot+AND+all%3Aboundary" in url
    assert agent.startswith("minipeek/") and timeout


def test_an_arxiv_error_and_an_unreachable_source_raise_research_error(web, monkeypatch):
    web["bodies"]["export.arxiv.org"] = ATOM_ERROR
    with pytest.raises(research.ResearchError, match="arXiv refused"):
        research.papers("x")

    def down(req, timeout=None):
        raise research.urllib.error.URLError("no route")

    monkeypatch.setattr(research.urllib.request, "urlopen", down)
    with pytest.raises(research.ResearchError, match="Hugging Face Hub"):
        research.models("x")


def test_hub_models_carry_task_library_counts_and_licence(web):
    a, b = research.models("classify", n=2, task="image-classification")
    assert (a["id"], a["task"], a["library"], a["downloads"], a["likes"], a["licence"]) == (
        "org/model-a", "image-classification", "transformers", 1200, 7, "apache-2.0")
    assert a["url"] == "https://huggingface.co/org/model-a"
    assert b["id"] == "org/model-b" and b["licence"] is None
    assert "pipeline_tag=image-classification" in web["seen"][0][0]


def test_hub_datasets_say_their_licence_and_whether_it_allows_publishing(web):
    a, b, c = research.datasets("cuts")
    assert (a["licence"], a["commercial"], a["size"], a["task"]) == ("cc-by-4.0", True, "1K<n<10K", ["video-classification"])
    assert a["description"] == "Cuts in short videos." and a["url"] == "https://huggingface.co/datasets/org/data-a"
    assert (b["licence"], b["commercial"]) == ("cc-by-nc-4.0", False)  # `minipeek dataset` needs --explore-only
    assert (c["licence"], c["commercial"]) == ("mit", True)


def test_the_hub_client_is_used_when_installed(monkeypatch):
    class Card:
        def to_dict(self):
            return {"license": "cc0-1.0"}

    class Info:
        def __init__(self, id, **kw):
            self.id, self.tags, self.card_data = id, kw.get("tags", []), kw.get("card")
            self.downloads, self.likes, self.pipeline_tag, self.library_name = 5, 1, kw.get("task"), None

    class Api:
        def list_models(self, **kw):
            assert kw["filter"] == "text-classification" and kw["limit"] == 1
            return [Info("org/model-a", task="text-classification", tags=["license:mit"])]

        def list_datasets(self, **kw):
            return [Info("org/data-a", tags=["size_categories:n<1K"], card=Card())]

    monkeypatch.setitem(sys.modules, "huggingface_hub", type(sys)("huggingface_hub"))
    sys.modules["huggingface_hub"].HfApi = Api
    [m] = research.models("q", 1, task="text-classification")
    assert (m["licence"], m["task"]) == ("mit", "text-classification")
    [d] = research.datasets("q")
    assert (d["licence"], d["commercial"], d["size"]) == ("cc0-1.0", True, "n<1K")


def test_the_command_prints_json_and_a_table(web, capsys):
    assert cli.main(["research", "datasets", "cuts", "-n", "3", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [d["id"] for d in out] == ["org/data-a", "org/data-b", "org/data-c"]
    assert cli.main(["research", "datasets", "cuts"]) == 0
    assert "explore only" in capsys.readouterr().out
    assert cli.main(["research", "papers", "shot boundary"]) == 0
    assert "Fast Shot Boundary Detection" in capsys.readouterr().out
    web["bodies"]["export.arxiv.org"] = ATOM_ERROR
    assert cli.main(["research", "papers", "x"]) == 1 and "research: arXiv" in capsys.readouterr().err


def _mcp(calls):
    from minipeek.mcp import serve
    from minipeek.store import Store

    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
    msgs += [{"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": n, "arguments": a}}
             for i, (n, a) in enumerate(calls, 3)]
    out = io.StringIO()
    serve(Store(), io.StringIO("\n".join(json.dumps(m) for m in msgs) + "\n"), out)
    return {r["id"]: r for r in map(json.loads, out.getvalue().splitlines())}


def test_mcp_lists_and_calls_research_measure_board_and_import(home, web, tmp_path):
    rows = tmp_path / "rows.jsonl"
    rows.write_text("\n".join(json.dumps({"vid": f"v{i}", "segments": [{"start": 0, "end": 4, "label": "a"}],
                                          "dur": 10}) for i in range(4)) + "\n")
    key = tmp_path / "cuts.key.yaml"
    pred = {f"v{i}": {"spans": [{"start": 0, "end": 4, "label": "a"}]} for i in range(4)}
    calls = [("research_papers", {"query": "shot boundary", "n": 2}),
             ("research_models", {"query": "classify"}),
             ("research_datasets", {"query": "cuts"}),
             ("dataset_import", {"source": str(rows), "key": str(key), "dataset": "cuts", "truth": "person", "id": "vid",
                                 "spans": "segments", "length": "dur", "licence": "cc-by-4.0"}),
             ("measure", {"key": str(key), "predicted": pred, "name": "first", "cost": 0.001, "seconds": 1}),
             ("board", {"dataset": "cuts"}),
             ("board", {}),
             ("dataset_import", {"source": str(rows), "key": str(tmp_path / "nc.yaml"), "dataset": "nc", "truth": "person",
                                 "id": "vid", "spans": "segments", "licence": "cc-by-nc-4.0"})]
    r = _mcp(calls)
    assert "research" in r[1]["result"]["instructions"]
    names = {t["name"] for t in r[2]["result"]["tools"]}
    assert {"research_papers", "research_models", "research_datasets", "measure", "board", "dataset_import"} <= names
    body = lambda i: json.loads(r[i]["result"]["content"][0]["text"])  # noqa: E731
    assert not any(r[i]["result"]["isError"] for i in range(3, 10)), [r[i]["result"]["content"][0]["text"] for i in range(3, 11)]
    assert body(3)[0]["id"] == "2101.00001v2"
    assert body(4)[0]["licence"] == "apache-2.0"
    assert [d["commercial"] for d in body(5)] == [True, False, True]
    imp = body(6)
    assert (imp["objects"], imp["use"], imp["licence"]) == (4, "publish", "cc-by-4.0")
    assert key.exists() and (tmp_path / "cuts.key.yaml.sources.json").exists()
    m = body(7)
    assert m["trial"] == 1 and m["measures"]["span_f1"] == 1.0 and "verdict" in m and "inputs" not in m
    assert body(8)["dataset"] == "cuts" and body(8)["tables"][0]["trials"][0]["name"] == "first"
    assert body(9)[0]["dataset"] == "cuts"
    assert r[10]["result"]["isError"] and "explore-only" in r[10]["result"]["content"][0]["text"]
