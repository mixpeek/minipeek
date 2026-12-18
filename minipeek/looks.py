"""Searches for wordless media, written on this machine with no model key.

When samples carry no words and no examples come with them, something has to say what each file holds. A model with a
key does it best (judge.Judge.write_queries). Without one, this module reads each file three ways, each independent of
the others:

- what a frame shows: the default image model scores the frame against a fixed list of everyday things, and the two that set this frame
  apart from the rest of the samples become the search ("a boxing ring, a crowd");
- what is written in it: the OCR program reads the frame, and real words become the search (a title card);
- what is said: the speech model's transcript, a run of words from the middle of the file.

Each search expects the file it came from. Frames are read at different times from the ones a decomposition is most
likely to sample, so a search does not simply find its own frame again.
"""

from __future__ import annotations

from . import defaults

import random
import re
from pathlib import Path

import numpy as np

from . import media

CONCEPTS = """
a person|a man|a woman|a child|a baby|a crowd of people|a group of soldiers|a police officer|a firefighter|a doctor|a nurse|
a politician giving a speech|a man in a suit|a woman in a dress|a fashion model|an athlete|a boxer|a football player|a runner|
a swimmer|a skier|a dancer|a musician|a singer|a band playing music|an orchestra|a farmer|a worker in a factory|a construction worker|
a sailor|a pilot|an astronaut|a scientist in a laboratory|a teacher in a classroom|students|a chef cooking|a family at home|
an old man|an old woman|a bride and groom|a parade|a protest with banners|people waving flags|a ceremony|a funeral|a celebration|
a sports match|a boxing ring|a football game|a baseball game|a basketball game|a race|a horse race|a car race|a bicycle race|
a tennis match|a golf course|a swimming pool|an ice rink|a ski slope|a stadium full of people|
a car|a truck|a bus|a train|a tram|a motorcycle|a bicycle|an airplane|a helicopter|a rocket launch|a ship|a boat|a submarine|
a tank|a military vehicle|a tractor|a fire engine|an ambulance|a horse-drawn cart|a strange machine|a robot|
a dog|a cat|a horse|a cow|a sheep|a pig|a chicken|a bird|an elephant|a lion|a monkey|a bear|a fish|an insect|a snake|
a city street|tall buildings|a skyscraper|a bridge|a road|a highway|a railway station|an airport|a harbour|a factory|
a farm|a field of crops|a forest|a mountain|a desert|a beach|the ocean|a lake|a river|a waterfall|snow|ice|a park|a garden|
a church|a castle|a palace|a monument|a statue|a museum|a shop|a market|a restaurant|a kitchen|a living room|a bedroom|an office|
a hospital|a school|a courtroom|a parliament|a stage|a theatre|a television studio|a newsroom|a laboratory|a library|
fire|smoke|an explosion|a flood|a storm|rain|lightning|a sunset|the night sky|the moon|planets in space|the earth from space|
a map|a chart or graph|a diagram|a title card with text|a document|a newspaper|a book|a sign|a screen with text|a logo|
a computer|a phone|a camera|a microphone|a television|a radio|a clock|money|food on a plate|drinks|a cake|fruit|vegetables|
clothing|a hat|a coat with a fur collar|shoes|jewellery|a uniform|a costume|a weapon|a gun|a sword|a flag|a trophy|a medal|
a building on fire|ruins|a damaged building|a construction site|a crane|a machine|tools|a car crash|a plane crash|
people shaking hands|people dancing|people eating|people working|people fighting|people running|people swimming|people climbing|
a man climbing a building|people marching|people cheering|people sitting at a table|a meeting|an interview|a press conference|
a black and white photo|a cartoon|an animation|a drawing|a painting|text on a plain background|a close-up of a face|
an aerial view|an underwater scene|an indoor scene|an outdoor scene|a night scene|a crowd in the street|an empty street|
"""
CONCEPTS = [c.strip() for c in CONCEPTS.replace("\n", "").split("|") if c.strip()]
# colours, for pictures where colour is what sets one apart
CONCEPTS += [f"something {c}" for c in ("red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black",
                                        "white", "grey")]

WORD = re.compile(r"[A-Za-z]{3,}")


def _frames(o: dict, kind: str, times=(0.3, 0.7)) -> list[bytes]:
    path = o.get("file")
    if not path:
        return []
    if kind == "images":
        return [Path(path).read_bytes()]
    if kind == "videos":
        d = media.duration(path)
        return media.frames_at(path, [max(0.0, d * t) for t in times]) if d > 0 else []
    return []


def _words(text: str) -> list[str]:
    """Real words: what OCR reads on a title card, without the noise it reads in a photograph."""
    w = WORD.findall(text or "")
    if len(w) < 3:
        return []
    vowel = sum(1 for x in w if re.search(r"[aeiouAEIOU]", x)) / len(w)
    return w if vowel > 0.8 else []


def local_queries(objs: dict, n: int = 24, seed: int = 0) -> list[dict]:
    """Searches for wordless samples, each expecting its own file: [{query, expect, family}]."""
    from .embed import embedder

    rng = random.Random(seed)
    items = [(kind, o) for kind in ("videos", "images", "audios") for o in objs.get(kind, [])]
    out: list[dict] = []
    # what is said, and what is written
    looks: list[tuple[str, dict, bytes]] = []
    for kind, o in items:
        if kind in ("videos", "audios") and o.get("file"):
            try:
                segs = media.transcript(o["file"])
            except Exception:  # the speech model missing or failing: the other two readings still run
                segs = []
            words = " ".join(s["text"] for s in segs).split()
            if len(words) >= 12:
                mid = len(words) // 2 - 5
                out.append({"query": " ".join(words[mid: mid + 10]), "expect": [o["source"]], "family": "speech"})
        for fr in _frames(o, kind):
            looks.append((kind, o, fr))
    for kind, o, fr in looks:
        try:
            w = _words(media.ocr(fr))
        except Exception:
            w = []
        if w and not any(q["family"] == "text" and q["expect"] == [o["source"]] for q in out):
            out.append({"query": " ".join(w[:8]), "expect": [o["source"]], "family": "text"})
    # what a frame shows, against the rest of the samples
    if looks:
        emb = embedder(defaults.get("outputs.image"))
        img = np.asarray(emb.image([fr for _k, _o, fr in looks]))
        txt = np.asarray(emb.text([f"a photo of {c.removeprefix('a ').removeprefix('an ')}" if not c.startswith(("a photo", "text"))
                                   else c for c in CONCEPTS], role="query"))
        sim = img @ txt.T
        apart = sim - sim.mean(axis=0, keepdims=True)  # what sets this frame apart from the others
        seen: set[str] = set()
        for i, (_kind, o, _fr) in enumerate(looks):
            if o["source"] in seen:
                continue  # one picture search per file; its other frame is what the search has to find
            top = [CONCEPTS[j] for j in np.argsort(-apart[i])[:2]]
            out.append({"query": " and ".join(top), "expect": [o["source"]], "family": "picture"})
            seen.add(o["source"])
    rng.shuffle(out)
    by_family: dict[str, list[dict]] = {}
    for q in out:
        by_family.setdefault(q["family"], []).append(q)
    keep: list[dict] = []
    while len(keep) < n and any(by_family.values()):  # an even mix, so no one reading decides the climb
        for fam in sorted(by_family):
            if by_family[fam] and len(keep) < n:
                keep.append(by_family[fam].pop())
    return keep
