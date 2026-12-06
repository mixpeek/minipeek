"""The matrix's datasets, built as a user would hand them to explore: sample files, and maybe examples.

Each builder writes `samples/` under the directory it is given and returns the truth: every question with the samples
that answer it. The scenario (scenarios.yaml) then decides what explore sees of that truth: all of it, the questions
alone, nothing, a noisy copy, or five files of it.

Public sets (sets/*.set.json, input-set@1 with the A-1b extensions, built by Mixpeek's research lane from public data;
licences are in each file's `source`) are rebuilt from their media URLs. A file already on disk is used when
MATRIX_MEDIA names a directory holding it (by the URL's file name or the set's `file`); otherwise it is downloaded once
into minipeek's media cache. Pieces (stories, topics, pages) are cut from their roots with ffmpeg or pdftoppm.

Synthetic sets are generated from a seed, the same bytes every run, so CI can hold minipeek to them.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SETS = HERE / "sets"


# ---- media -------------------------------------------------------------------------------------------------------------

def _media(url: str | None = None, file: str | None = None) -> Path:
    """A set's media file: from MATRIX_MEDIA when it is there, else downloaded once."""
    names = [n for n in (file, Path(url.split("?")[0]).name if url else None) if n]
    roots = [Path(x).expanduser() for x in (os.environ.get("MATRIX_MEDIA") or "").split(os.pathsep) if x]
    for r in roots:
        for n in names:
            hits = list(r.rglob(n)) if r.exists() else []
            if hits:
                return hits[0]
    if not url:
        raise FileNotFoundError(f"no media for {names}: set MATRIX_MEDIA to a directory holding it")
    from minipeek import media

    return media.local_path(url)


def _cut(src: Path, a: float, b: float, dest: Path) -> Path:
    if not dest.exists():
        args = ["ffmpeg", "-v", "error", "-y", "-ss", f"{a:.3f}", "-i", str(src), "-t", f"{max(0.1, b - a):.3f}"]
        args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-c:a", "aac"] if dest.suffix == ".mp4" else ["-ac", "1", "-ar", "16000"]
        subprocess.run(args + [str(dest)], check=True, timeout=600)
    return dest


def _set(name: str) -> dict:
    p = SETS / f"{name}.set.json"
    if not p.exists():
        p = HERE.parent / "examples" / "products" / f"{name}.set.json"
    return json.loads(p.read_text())


def _truth(st: dict, entity_of) -> list[dict]:
    """[{query, expect: [sample names], kind}] from a set's queries; entity_of maps a true positive to sample names."""
    out = []
    for q in st["queries"]:
        exp: list[str] = []
        if not q.get("no_answer"):
            for tp in q.get("true_positives") or []:
                if any(l.get("relevant") is False for l in tp.get("labels") or []) and not any(l.get("relevant") for l in tp.get("labels") or []):
                    continue
                for n in entity_of(tp):
                    if n not in exp:
                        exp.append(n)
            if not exp:
                continue  # its answer is not among the samples this scenario gives
        out.append({"query": q["text"], "expect": exp, "kind": q.get("kind")})
    return out


def _spans_on(st: dict, tp: dict, root: str) -> list[tuple[float, float]]:
    """A true positive's pieces placed on the root's clock."""
    objs = {o["object_id"]: o for o in st["objects"]}
    out = []
    for pc in tp.get("pieces") or []:
        sp = pc.get("span")
        o = objs.get(pc["object_id"])
        if not o or not isinstance(sp, list):
            continue
        if o["object_id"] == root:
            out.append((sp[0], sp[1]))
            continue
        for par in o.get("parents") or []:
            if par.get("object_id") == root and par.get("at_s") is not None:
                out.append((par["at_s"] + sp[0], par["at_s"] + sp[1]))
    return out


# ---- public sets -------------------------------------------------------------------------------------------------------

def products(out: Path) -> list[dict]:
    """ABO listings: one row per product, its attributes and every photo of it (product > images)."""
    st = _set("products")
    s = out / "samples"
    (s / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    kids: dict[str, list[str]] = {}
    for o in st["objects"]:
        if o["role"] == "image" and o["media"].get("url"):
            par = o["parents"][0]["object_id"] if o.get("parents") else o["object_id"]  # an orphan photo is its own row
            src = _media(o["media"]["url"])
            dest = s / "img" / f"{o['object_id']}{src.suffix or '.jpg'}"
            if not dest.exists():
                dest.write_bytes(src.read_bytes())
            kids.setdefault(par, []).append(f"img/{dest.name}")
    for o in st["objects"]:
        if o["role"] == "product":
            a = o.get("attributes") or {}
            rows.append({"id": o["object_id"], "title": o.get("label") or o["object_id"],
                         **{k: v for k, v in a.items() if isinstance(v, (str, int, float)) and k != "abo_item_id"},
                         "images": kids.get(o["object_id"], [])})
    for oid in set(kids) - {r["id"] for r in rows}:
        o = next(x for x in st["objects"] if x["object_id"] == oid)
        rows.append({"id": oid, "title": o.get("label") or oid, "images": kids[oid]})
    (s / "products.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    have = {r["id"] for r in rows}
    return _truth(st, lambda tp: [tp["entity"]] if tp["entity"] in have else [])


def space(out: Path) -> list[dict]:
    """NASA missions: one row per mission with its summary text, photos and videos (mixed modality)."""
    st = _set("space_entities")
    s = out / "samples"
    (s / "media").mkdir(parents=True, exist_ok=True)
    rows: dict[str, dict] = {}
    for o in st["objects"]:
        if o["role"] == "entity":
            a = o.get("attributes") or {}
            rows[o["object_id"]] = {"id": o["object_id"], "title": o.get("label"), **{k: v for k, v in a.items() if isinstance(v, (str, int, float, bool))},
                                    "summary": "", "images": [], "videos": []}
    for o in st["objects"]:
        par = (o.get("parents") or [{}])[0].get("object_id")
        if par not in rows:
            continue
        m = o.get("media") or {}
        if o["role"] == "text":
            rows[par]["summary"] = (rows[par]["summary"] + " " + (m.get("text") or "")).strip()
        elif o["role"] in ("image", "video") and m.get("url"):
            src = _media(m["url"], m.get("file"))
            dest = s / "media" / f"{o['object_id']}{src.suffix or ('.jpg' if o['role'] == 'image' else '.mp4')}"
            if not dest.exists():
                dest.write_bytes(src.read_bytes())
            rows[par]["images" if o["role"] == "image" else "videos"].append(f"media/{dest.name}")
    (s / "missions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    return _truth(st, lambda tp: [tp["entity"]] if tp["entity"] in rows else [])


def newsreel_stories(out: Path) -> list[dict]:
    """Universal Newsreel stories, each cut from its reel: find the story (story > scenes > frames)."""
    st = _set("newsreels")
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    objs = {o["object_id"]: o for o in st["objects"]}
    stories = {}
    for o in st["objects"]:
        if o["role"] == "story":
            par = o["parents"][0]
            root = objs[par["object_id"]]
            src = _media(root["media"]["url"])
            a = par["at_s"] + (par.get("src_in_s") or 0)
            b = a + o["duration_s"]
            _cut(src, a, b, s / f"{o['object_id']}.mp4")
            stories[o["object_id"]] = (par["object_id"], par["at_s"], par["at_s"] + o["duration_s"])

    def entity_of(tp):
        root = tp["entity"]
        spans = _spans_on(st, tp, root)
        hits = []
        for sid, (r, a, b) in stories.items():
            if r == root and any(min(b, y) - max(a, x) > 0 for x, y in spans):
                hits.append(f"{sid}.mp4")
        return hits
    return _truth(st, entity_of)


def audio_topics(out: Path) -> list[dict]:
    """AMI meeting topics, each cut from its meeting's audio: find the topic (speech only)."""
    st = _set("audio_meetings")
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    objs = {o["object_id"]: o for o in st["objects"]}
    topics = {}
    for o in st["objects"]:
        if o["role"] == "topic":
            par = o["parents"][0]
            root = objs[par["object_id"]]
            src = _media(root["media"]["url"])
            _cut(src, par["at_s"], par["at_s"] + o["duration_s"], s / f"{o['object_id']}.wav")
            topics[o["object_id"]] = (par["object_id"], par["at_s"], par["at_s"] + o["duration_s"])

    def entity_of(tp):
        root = tp["entity"]
        spans = _spans_on(st, tp, root)
        return [f"{t}.wav" for t, (r, a, b) in topics.items() if r == root and any(min(b, y) - max(a, x) > 0 for x, y in spans)]
    return _truth(st, entity_of)


def audio_meetings(out: Path) -> list[dict]:
    """Four whole AMI meetings (about 21 minutes each): long-form audio, find the meeting."""
    st = _set("audio_meetings")
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    have = set()
    for o in st["objects"]:
        if o["role"] == "meeting":
            src = _media(o["media"]["url"])
            dest = s / f"{o['object_id']}.wav"
            if not dest.exists():
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dest)], check=True, timeout=600)
            have.add(o["object_id"])
    return _truth(st, lambda tp: [f"{tp['entity']}.wav"] if tp["entity"] in have else [])


def _page_of(st: dict, tp: dict) -> list[tuple[str, int]]:
    """(document, page) for each piece of a true positive: a page, a region on one, or a span on the document."""
    objs = {o["object_id"]: o for o in st["objects"]}
    out = []
    for pc in tp.get("pieces") or []:
        o = objs.get(pc["object_id"])
        while o is not None:
            if o["role"] == "document":
                sp = pc.get("span")
                if isinstance(sp, dict) and sp.get("page"):
                    out.append((o["object_id"], int(sp["page"])))
                break
            if o["role"] == "page":
                if o.get("parents"):
                    out.append((o["parents"][0]["object_id"], int((o.get("attributes") or {}).get("page_no") or 0)))
                else:  # an orphan page: its own answer
                    out.append((o["object_id"], 0))
                break
            par = (o.get("parents") or [{}])[0].get("object_id")
            o = objs.get(par)
    return out


def doc_pages(out: Path) -> list[dict]:
    """Every page of two public PDFs, as page images: find the page (its words are only in the picture)."""
    st = _set("documents")
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    for o in st["objects"]:
        if o["role"] == "document":
            pdf = _media(o["media"]["url"])
            if not list(s.glob(f"{o['object_id']}-p*.png")):
                subprocess.run(["pdftoppm", "-r", "60", "-png", str(pdf), str(s / f"{o['object_id']}-p")], check=True, timeout=900)
    for o in st["objects"]:  # orphan pages (no document): a sample of their own
        if o["role"] == "page" and not o.get("parents") and o["media"].get("file"):
            dest = s / f"{o['object_id']}.png"
            try:
                if not dest.exists():
                    src = _media(o["media"].get("url"), o["media"]["file"])
                    if src.read_bytes()[:5] == b"%PDF-":  # a page kept as a one-page PDF: its picture, as the others
                        subprocess.run(["pdftoppm", "-r", "60", "-png", "-singlefile", str(src), str(dest.with_suffix(""))],
                                       check=True, timeout=300)
                    else:
                        dest.write_bytes(src.read_bytes())
            except FileNotFoundError:  # cut by a recipe this checkout does not run: its questions are left out
                pass
    names = {p.name for p in s.glob("*.png")}

    def entity_of(tp):
        hits = []
        for doc, page in _page_of(st, tp):
            if page == 0 and f"{doc}.png" in names:
                hits.append(f"{doc}.png")
                continue
            for n in names:
                if n.startswith(f"{doc}-p") and int(n.rsplit("-", 1)[1].split(".")[0]) == page:
                    hits.append(n)
        return hits
    return _truth(st, entity_of)


def doc_pdfs(out: Path) -> list[dict]:
    """The two PDFs themselves (48 and about 70 pages): find the document."""
    st = _set("documents")
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    have = set()
    for o in st["objects"]:
        if o["role"] == "document":
            dest = s / f"{o['object_id']}.pdf"
            if not dest.exists():
                dest.write_bytes(_media(o["media"]["url"]).read_bytes())
            have.add(o["object_id"])
    return _truth(st, lambda tp: [f"{tp['entity']}.pdf"] if tp["entity"] in have else [])


def scifact(out: Path, n_queries: int = 60, n_docs: int = 1500) -> list[dict]:
    """SciFact (BEIR): scientific claims against abstracts, a seeded slice (every relevant abstract plus distractors)."""
    from huggingface_hub import snapshot_download

    d = Path(snapshot_download("mteb/scifact", repo_type="dataset"))
    corpus = {str(x["_id"]): x for x in map(json.loads, (d / "corpus.jsonl").read_text().splitlines()) if x}
    queries = {str(q["_id"]): q["text"] for q in map(json.loads, (d / "queries.jsonl").read_text().splitlines()) if q}
    rel: dict[str, list[str]] = {}
    for x in (d / "qrels" / "test.jsonl").read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            rel.setdefault(str(r["query-id"]), []).append(str(r["corpus-id"]))
    rng = random.Random(7)
    qids = sorted(rng.sample(sorted(q for q in rel if q in queries), n_queries))
    keep = {c for q in qids for c in rel[q]}
    keep |= set(rng.sample(sorted(set(corpus) - keep), max(0, n_docs - len(keep))))
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    (s / "abstracts.jsonl").write_text("".join(json.dumps({"id": c, "title": corpus[c].get("title") or "", "text": corpus[c].get("text") or ""}) + "\n"
                                               for c in sorted(keep)))
    return [{"query": queries[q], "expect": rel[q], "kind": "meaning"} for q in qids]


# ---- synthetic sets (CI) -----------------------------------------------------------------------------------------------

TOPICS = {
    "volcano": "lava magma eruption crater ash basalt caldera",
    "orchard": "apple pear blossom pruning harvest cider graft",
    "harbor": "ship dock crane container tide pier tugboat",
    "glacier": "ice crevasse moraine snowfield melt fjord serac",
    "bakery": "flour dough oven sourdough crust yeast pastry",
    "observatory": "telescope nebula galaxy star mirror dome comet",
    "railway": "train track signal locomotive platform freight carriage",
    "reef": "coral fish lagoon snorkel anemone turtle kelp",
}
FILLER = "the of and a to in is that it was for on are with as at be this have from or by one had".split()


def _sentence(rng: random.Random, words: str, n: int = 12) -> str:
    w = words.split()
    return " ".join(rng.choice(w) if rng.random() < 0.45 else rng.choice(FILLER) for _ in range(n)).capitalize() + "."


def synth_notes(out: Path, n: int = 40) -> list[dict]:
    """Short notes, one topic each."""
    rng = random.Random(11)
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    by: dict[str, list[str]] = {}
    for i in range(n):
        t = list(TOPICS)[i % len(TOPICS)]
        name = f"note{i + 1:03d}.txt"
        (s / name).write_text(" ".join(_sentence(rng, TOPICS[t]) for _ in range(3)))
        by.setdefault(t, []).append(name)
    return [{"query": " ".join(TOPICS[t].split()[:3]), "expect": v, "kind": "meaning"} for t, v in by.items()] + \
           [{"query": " ".join(TOPICS[t].split()[3:6]), "expect": v, "kind": "meaning"} for t, v in by.items()]


def synth_long(out: Path, n: int = 12) -> list[dict]:
    """Long reports, each a few paragraphs on different topics: a search names one paragraph's topic and a rare word."""
    rng = random.Random(13)
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    truth = []
    for i in range(n):
        ts = rng.sample(list(TOPICS), 4)
        marker = f"zq{i:02d}{rng.choice('bcdfgh')}"
        paras = []
        for j, t in enumerate(ts):
            body = " ".join(_sentence(rng, TOPICS[t]) for _ in range(5))
            if j == 2:
                body += f" The {marker} survey covered the {t}."
            paras.append(body)
        name = f"report{i + 1:02d}.md"
        (s / name).write_text(f"# Report {i + 1}\n\n" + "\n\n".join(paras))
        truth.append({"query": f"{marker} survey of the {ts[2]}", "expect": [name], "kind": "piece_to_parent"})
    return truth


COLOURS = ["red", "green", "blue", "yellow", "white", "black", "orange", "purple"]


def synth_videos(out: Path, n: int = 10) -> list[dict]:
    """Short videos of coloured scenes: find the videos that show a colour."""
    rng = random.Random(17)
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    by: dict[str, list[str]] = {}
    for i in range(n):
        cs = rng.sample(COLOURS, 3)
        name = f"clip{i + 1:02d}.mp4"
        if not (s / name).exists():
            inputs, filt = [], ""
            for j, c in enumerate(cs):
                inputs += ["-f", "lavfi", "-i", f"color=c={c}:s=96x64:d=2:r=5"]
                filt += f"[{j}:v]"
            subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", filt + f"concat=n={len(cs)}:v=1:a=0",
                            "-pix_fmt", "yuv420p", str(s / name)], check=True, timeout=120)
        for c in cs:
            by.setdefault(c, []).append(name)
    return [{"query": f"a {c} screen", "expect": v, "kind": "piece_to_parent"} for c, v in sorted(by.items())]


def synth_images(out: Path, n: int = 24) -> list[dict]:
    """Plain coloured images, each with a sidecar description: find by colour or by the words."""
    rng = random.Random(19)
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    by: dict[str, list[str]] = {}
    for i in range(n):
        c = COLOURS[i % len(COLOURS)]
        t = list(TOPICS)[i % len(TOPICS)]
        name = f"img{i + 1:02d}.jpg"
        if not (s / name).exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={c}:s=64x64:d=1", "-frames:v", "1", str(s / name)],
                           check=True, timeout=60)
        (s / f"img{i + 1:02d}.txt").write_text(f"A {c} card about the {t}: " + _sentence(rng, TOPICS[t], 8))
        by.setdefault(c, []).append(name)
    return [{"query": f"{c} card", "expect": v, "kind": "meaning"} for c, v in sorted(by.items())]


SIGN_WORDS = ("BAKER", "CEDAR", "DELTA", "EMBER", "FALCON", "GARNET", "HARBOR", "IVORY", "JUNIPER", "KESTREL",
              "LANTERN", "MAPLE", "NORTH", "OPAL", "PILOT", "QUARRY", "RAVEN", "SUMMIT", "TIMBER", "UNION")


def _scene(path: Path, colour: str, text: str | None = None) -> None:
    """A still of one colour; with text, a small caption in a corner, as a plate or a label sits in a real frame:
    an image model sees the colour and not the digits, OCR reads them."""
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (640, 360), colour)
    if text:
        d = ImageDraw.Draw(im)
        d.rectangle((424, 300, 632, 344), fill="white")
        d.text((432, 306), text, fill="black", font=ImageFont.load_default(size=26))
    im.save(path)


def synth_deep_videos(out: Path, n: int = 150, words: int = 4) -> list[dict]:
    """Videos of three coloured scenes; one scene carries a small label in a corner. A colour is found from the
    scenes; what a label says is found only by reading the scene's text (videos > segments > OCR text), so a
    question set of both wants two branches of one tree, fused."""
    rng = random.Random(23)
    s = out / "samples"
    s.mkdir(parents=True, exist_ok=True)
    # mostly digits on a few words: an image model may read a big word, not which of many small numbers is shown
    codes = rng.sample([f"{w} {d}" for w in SIGN_WORDS[:words] for d in range(1000, 10000)], n)
    by: dict[str, list[str]] = {}
    qs = []
    tmp = out / "stills"
    tmp.mkdir(exist_ok=True)
    for i in range(n):
        cs = rng.sample([c for c in COLOURS if c != "white"], 3)  # the label is white
        name = f"deep{i + 1:03d}.mp4"
        at = rng.randrange(3)
        if not (s / name).exists():
            inputs, filt = [], ""
            for j, c in enumerate(cs):
                still = tmp / f"s{i + 1:03d}_{j}.png"
                _scene(still, c, codes[i] if j == at else None)
                inputs += ["-loop", "1", "-t", "6", "-r", "5", "-i", str(still)]
                filt += f"[{j}:v]format=yuv420p,setsar=1[v{j}];"
            filt += "".join(f"[v{j}]" for j in range(3)) + "concat=n=3:v=1:a=0"
            subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", filt, "-pix_fmt", "yuv420p", str(s / name)],
                           check=True, timeout=120)
        qs.append({"query": f"the clip labelled {codes[i]}", "expect": [name], "kind": "deep"})
        for c in cs:
            by.setdefault(c, []).append(name)
    return qs + [{"query": f"a {c} scene", "expect": v, "kind": "piece_to_parent"} for c, v in sorted(by.items())]


def _questions(out: Path, items: list[tuple[str, str, str | None, bytes | None]], per: int, what: str) -> list[dict]:
    """Questions written by a model from each item's own content and labelled to that item, so a row has enough of
    them for the held-out third to separate a winner from round 0. items: (sample name, text, kind, image). Cached
    beside the samples; explore's label audit reads them like any other labels."""
    from minipeek import llm

    # kept in the repository, so a row's questions are the same on every machine and no model is called again
    cache = Path(__file__).parent / "sets" / "questions" / f"{out.name}.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    have = json.loads(cache.read_text()) if cache.exists() else {}
    schema = {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "string"}}}, "required": ["questions"]}
    for name, text, _kind, image in items:
        if name in have:
            continue
        prompt = (f"Write {per} different search queries a person would type to find this {what} in a large collection of "
                  f"similar ones. Each must be answered by this {what} alone: name a detail found here and in few others (a number, "
                  "a name, a heading, a particular claim or phrase), never only the general subject, which many share. Use "
                  "plain words, as a searcher would; do not copy a whole sentence or title. Return JSON {\"questions\": [...]}.")
        try:
            _raw, parsed = llm.generate(prompt, text=text or None, images=[image] if image else None, schema=schema)
            have[name] = [q.strip() for q in (parsed or {}).get("questions", []) if isinstance(q, str) and q.strip()][:per]
        except Exception as ex:  # an item the model can't read gives no questions; the rest still do
            have[name] = []
            print(f"questions for {name}: {type(ex).__name__}: {str(ex)[:160]}")
        cache.write_text(json.dumps(have, indent=1))
    return [{"query": q, "expect": [name], "kind": "generated"} for name, qs in sorted(have.items()) for q in qs]


def products_qa(out: Path) -> list[dict]:
    """The products set with three written questions per product: enough for a held-out third of 50 or more."""
    base = products(out)
    rows = [json.loads(line) for line in (out / "samples" / "products.jsonl").read_text().splitlines() if line.strip()]
    items = [(r["id"], json.dumps({k: v for k, v in r.items() if k != "images"}), "product", None) for r in rows]
    return base + _questions(out, items, 3, "product")


def pages_qa(out: Path) -> list[dict]:
    """Every page image of the documents set with two written questions per page, from the picture itself."""
    base = doc_pages(out)
    items = [(p.name, "", "page", p.read_bytes()) for p in sorted((out / "samples").glob("*.png"))]
    return base + _questions(out, items, 2, "page of a document")


def topics_qa(out: Path) -> list[dict]:
    """The meeting topics with seven written questions per topic, from its own transcript (local Whisper)."""
    from minipeek import media

    base = audio_topics(out)
    items = []
    for w in sorted((out / "samples").glob("*.wav")):
        said = " ".join(x.get("text", "") for x in media.transcript(str(w)) or [])
        items.append((w.name, said[:6000], "recording", None))
    return base + _questions(out, [i for i in items if len(i[1]) > 200], 7, "part of a meeting recording")


BUILDERS = {"products": products, "space": space, "newsreel_stories": newsreel_stories, "audio_topics": audio_topics,
            "audio_meetings": audio_meetings, "doc_pages": doc_pages, "doc_pdfs": doc_pdfs, "scifact": scifact,
            "synth_notes": synth_notes, "synth_long": synth_long, "synth_videos": synth_videos, "synth_images": synth_images,
            "synth_deep_videos": synth_deep_videos, "synth_deep_videos_ci": lambda out: synth_deep_videos(out, 36, words=1),
            "products_qa": products_qa, "pages_qa": pages_qa, "topics_qa": topics_qa,
            "scifact_evidence": lambda out: scifact(out, 150, 600)}


def build(dataset: str, out: Path) -> list[dict]:
    """Build once per directory: the truth is cached beside the samples."""
    out.mkdir(parents=True, exist_ok=True)
    t = out / "truth.json"
    if t.exists() and (out / "samples").exists():
        return json.loads(t.read_text())
    truth = BUILDERS[dataset](out)
    t.write_text(json.dumps(truth, indent=1))
    return truth
