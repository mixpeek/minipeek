"""The decomposition lifecycle, end to end: iterate fast with minipeek, then scale with Mixpeek.

    python scripts/lifecycle.py examples/products/products.set.json --media ./media [--api URL] [--out lifecycle.json]

SET.json is a decomposition set: objects in roles (product, image, region), each with its parents, and queries with
their true positives. examples/products is 38 products, 53 images and 6 regions from Amazon Berkeley Objects (CC BY
4.0) with 53 labelled queries. Images are fetched once into --media as <object_id>.jpg; a region is cut from its
parent image. --api (with MIXPEEK_API_KEY) adds the last step on a Mixpeek API.

A1  Inputs: the objects as three tiers (products as text, their images, regions cut from the images), and the queries
    as a Mixpeek evaluation dataset graded by product, with the held-out third set aside (sha256 rule).
A2  Baseline: one tier, product text with e5. Applied to a fresh namespace and scored (F1, F2, NDCG@10 at k).
A3  Iterate: each variant is a manifest (another text, another model, a second and a third tier fused by product),
    applied to a fresh namespace and scored on the tuning queries only.
A4  Select by F2 on the tuning queries, tune the winner's retriever (minipeek tune), and confirm on held-out against
    the baseline.
B1  Scale with Mixpeek: export the winner as .mvs and its manifest, import into Mixpeek from the files, and run the
    held-out queries there. Local and Mixpeek rankings are compared query by query.

Every step records wall time, CPU time (this process and its children), peak memory and the store's size on disk.
"""

from __future__ import annotations

import os

# a shared machine: every thread pool capped at 4 unless the caller says otherwise (a full-core run belongs on a box of its own)
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MINIPEEK_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import copy
import json
import os
import resource
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import minipeek  # noqa: E402
from minipeek.evaluate import evaluate, heldout_ids, tune  # noqa: E402

K = 5
DATASET = "products-lifecycle"
E5 = "mixpeek://text_extractor@v1/multilingual_e5_large_instruct_v1"
MINILM = "mixpeek://text_extractor@v1/all_minilm_l6_v2_v1"
SIGLIP = "mixpeek://image_extractor@v1/google_siglip_base_v1"
PROFILE: list[dict] = []


def _du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


class step:
    def __init__(self, name: str, home: Path):
        self.name, self.home = name, home

    def __enter__(self):
        self.t, self.c = time.time(), time.process_time()
        self.ch = resource.getrusage(resource.RUSAGE_CHILDREN)
        return self

    def __exit__(self, *exc):
        ch = resource.getrusage(resource.RUSAGE_CHILDREN)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_mb = rss / (1 << 20) if sys.platform == "darwin" else rss / 1024
        rec = {"step": self.name, "wall_s": round(time.time() - self.t, 2),
               "cpu_s": round(time.process_time() - self.c + (ch.ru_utime - self.ch.ru_utime) + (ch.ru_stime - self.ch.ru_stime), 2),
               "peak_rss_mb": round(rss_mb, 1), "store_mb": round(_du(self.home) / 1e6, 2)}
        PROFILE.append(rec)
        print(f"  [{rec['step']}] {rec['wall_s']} s wall, {rec['cpu_s']} s cpu, peak {rec['peak_rss_mb']} MB, store {rec['store_mb']} MB", flush=True)


# ---- A1: inputs ------------------------------------------------------------------------------------------------------

def inputs(s: dict, media: Path):
    from PIL import Image

    by = {o["object_id"]: o for o in s["objects"]}

    def product_of(oid: str) -> str | None:
        o = by.get(oid)
        while o is not None and o["role"] != "product":
            ps = o.get("parents") or []
            o = by.get(ps[0]["object_id"]) if ps else None
        return o["object_id"] if o else None

    products, images, regions = [], [], []
    for o in s["objects"]:
        if o["role"] == "product":
            a = o.get("attributes") or {}
            facts = [f"{k.replace('_', ' ')}: {a[k]}" for k in ("brand", "product_type", "color", "style", "material") if a.get(k)]
            tax = " > ".join(a.get("taxonomy") or [])
            products.append({"product_id": o["object_id"], "title": o["label"],
                             "texts": {"name": o["label"], "listing": ". ".join([o["label"], *facts, tax])},
                             "brand": a.get("brand"), "color": a.get("color")})
        elif o["role"] == "image":
            f = media / f"{o['object_id']}.jpg"
            url = (o.get("media") or {}).get("url")
            if not f.exists() and url:  # fetched once, then read from --media
                import urllib.request

                media.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(url, f)
            if f.exists():
                images.append({"object_ref": o["object_id"], "product_id": product_of(o["object_id"]), "blobs": {"image": str(f)}})
        elif o["role"] == "region":
            parent = o["parents"][0]
            src = media / f"{parent['object_id']}.jpg"
            dst = media / f"{o['object_id']}.jpg"
            if src.exists() and not dst.exists():
                im = Image.open(src).convert("RGB")
                x0, y0, x1, y1 = parent["region"]["bbox"]
                w, h = im.size
                im.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))).save(dst, quality=92)
            if dst.exists():
                regions.append({"object_ref": o["object_id"], "product_id": product_of(o["object_id"]), "blobs": {"image": str(dst)}})
    queries = []
    for q in s["queries"]:
        rel = set()
        for tp in q.get("true_positives") or []:
            pid = product_of(tp.get("entity") or "") or tp.get("entity")
            if pid in by:
                rel.add(pid)
            for pc in tp.get("pieces") or []:
                p2 = product_of(pc["object_id"])
                if p2:
                    rel.add(p2)
        queries.append({"query_id": q["query_id"], "query_input": {"query": q["text"]},
                        "relevant_documents": sorted(rel), "family": q["kind"]})
    labels = {"dataset_name": DATASET, "relevance_field": "product_id", "queries": queries}
    held = heldout_ids(DATASET, [q["query_id"] for q in queries])
    return products, images, regions, labels, held


# ---- manifests -------------------------------------------------------------------------------------------------------

def manifest(name: str, products, images, regions, text_field: str, text_model: str, tiers: int, fusion: str = "rrf") -> str:
    model_out = text_model.rsplit("/", 1)[1]
    m = {"version": "1.0", "metadata": {"name": name}, "parameters": [{"name": "namespace", "type": "string", "default": name}],
         "namespaces": [{"name": "${{ params.namespace }}", "feature_extractors": [{"name": "text_extractor", "version": "v1"}]
                         + ([{"name": "image_extractor", "version": "v1"}] if tiers > 1 else [])}],
         "buckets": [{"name": "products", "namespace": "${{ params.namespace }}",
                      "schema": {"properties": {"name": {"type": "text"}, "listing": {"type": "text"},
                                                "product_id": {"type": "string", "required": True},
                                                "title": {"type": "string"}, "brand": {"type": "string"}, "color": {"type": "string"}}},
                      "unique_key": {"fields": ["product_id"], "default_policy": "upsert"}}],
         "collections": [{"name": "product_text", "namespace": "${{ params.namespace }}", "source": {"type": "bucket", "bucket": "products"},
                          "feature_extractor": {"feature_extractor_name": "text_extractor", "version": "v1",
                                                "input_mappings": {"text": text_field},
                                                "parameters": {"model": model_out},
                                                "field_passthrough": [{"source_path": "product_id"}, {"source_path": "title"},
                                                                      {"source_path": "brand"}, {"source_path": "color"}]}}],
         "retrievers": [], "seed": [{"bucket": "products", "objects": products}]}
    searches = [{"feature_uri": text_model, "collection_identifiers": ["product_text"],
                 "query": {"input_mode": "text", "value": "{{INPUT.query}}"}, "top_k": 50}]
    for tier, (bname, objs) in enumerate([("images", images), ("regions", regions)], start=2):
        if tiers < tier:
            break
        m["buckets"].append({"name": bname, "namespace": "${{ params.namespace }}",
                             "schema": {"properties": {"image": {"type": "image", "required": True},
                                                       "object_ref": {"type": "string", "required": True},
                                                       "product_id": {"type": "string"}}},
                             "unique_key": {"fields": ["object_ref"], "default_policy": "upsert"}})
        m["collections"].append({"name": f"{bname}_siglip", "namespace": "${{ params.namespace }}", "source": {"type": "bucket", "bucket": bname},
                                 "feature_extractor": {"feature_extractor_name": "image_extractor", "version": "v1",
                                                       "input_mappings": {"image": "image"},
                                                       "field_passthrough": [{"source_path": "product_id"}, {"source_path": "object_ref"}]}})
        m["seed"].append({"bucket": bname, "objects": objs})
        searches.append({"feature_uri": SIGLIP, "collection_identifiers": [f"{bname}_siglip"],
                         "query": {"input_mode": "text", "value": "{{INPUT.query}}"}, "top_k": 50})
    m["retrievers"].append({"name": "find_products", "namespace": "${{ params.namespace }}",
                            "description": "Products for a query, each product once.",
                            "collections": [c["name"] for c in m["collections"]],
                            "input_schema": {"query": {"type": "text", "required": True}},
                            "stages": [{"stage_name": "find", "stage_id": "feature_search", "stage_type": "filter",
                                        "parameters": {"searches": searches, "fusion": fusion, "final_top_k": 50}},
                                       {"stage_name": "per_product", "stage_id": "group_by", "stage_type": "reduce",
                                        "parameters": {"group_by_field": "product_id", "max_per_group": 1, "output_mode": "first"}},
                                       {"stage_name": "top", "stage_id": "limit", "stage_type": "reduce", "parameters": {"limit": K}}]})
    return yaml.safe_dump(m, sort_keys=False)


VARIANTS = [
    # name, text field, text model, tiers, fusion, why
    ("v0-baseline", "name", E5, 1, "rrf", "baseline: the product name, e5, one tier"),
    ("v1-listing", "listing", E5, 1, "rrf", "the whole listing (brand, type, color, style, material, category) as the text"),
    ("v2-minilm", "listing", MINILM, 1, "rrf", "the listing with MiniLM instead of e5"),
    ("v3-images", "listing", E5, 2, "rrf", "second tier: product images (SigLIP), fused with the text by product"),
    ("v4-regions", "listing", E5, 3, "rrf", "third tier: regions cut from room images, all three fused by product"),
    ("v5-images-max", "listing", E5, 2, "max", "two tiers, fused by the best score instead of rank"),
]


def score(svc, ns_name: str, labels: dict, ids: set[str] | None) -> dict:
    ds = copy.deepcopy(labels)
    if ids is not None:
        ds["queries"] = [q for q in ds["queries"] if q["query_id"] in ids]
    r = evaluate(svc, svc.ns(ns_name), "find_products", ds, K, None)
    return {"overall": {k: round(v, 4) for k, v in r["overall"].items() if isinstance(v, float)},
            "families": {f: round(v.get("f2", 0), 4) for f, v in r["families"].items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--media", required=True)
    ap.add_argument("--api")
    ap.add_argument("--out", default="lifecycle.json")
    a = ap.parse_args()
    home = Path(os.environ.get("MINIPEEK_HOME") or Path.home() / ".minipeek")
    s = json.loads(Path(a.set).read_text())
    rec: dict = {"set": s.get("set_id"), "k": K, "embeddings": os.environ.get("MINIPEEK_EMBEDDINGS", "auto"), "steps": {}}

    print("A1 inputs")
    with step("A1 inputs", home):
        products, images, regions, labels, held = inputs(s, Path(a.media))
        tuning = {q["query_id"] for q in labels["queries"]} - held
    rec["inputs"] = {"products": len(products), "images": len(images), "regions": len(regions),
                     "queries": len(labels["queries"]), "tuning": len(tuning), "heldout": sorted(held)}
    print(f"  {len(products)} products, {len(images)} images, {len(regions)} regions; {len(tuning)} tuning and {len(held)} held-out queries")

    svc = minipeek.local()
    results = {}
    for name, field, model, tiers, fusion, why in VARIANTS:
        print(f"{'A2' if name == 'v0-baseline' else 'A3'} {name}: {why}")
        text = manifest(name, products, images, regions, field, model, tiers, fusion)
        with step(f"{name} apply", home):
            r = svc.apply_manifest(text)
        ok = r.get("failed_count", 0) == 0
        with step(f"{name} eval", home):
            sc = score(svc, name, labels, tuning)
        docs = {c["collection_name"]: len(svc.ns(name).rows("collections", c["collection_id"])) for c in svc.ns(name).list("collections")}
        results[name] = {"why": why, "applied": ok, "documents": docs, "tuning": sc["overall"], "families": sc["families"]}
        print(f"  documents {docs}; tuning F2 {sc['overall'].get('f2')} F1 {sc['overall'].get('f1')} NDCG@10 {sc['overall'].get('ndcg10')}")
    rec["variants"] = results

    best = max((n for n in results if results[n]["applied"]), key=lambda n: results[n]["tuning"].get("f2", 0))
    print(f"A4 select: {best} (tuning F2 {results[best]['tuning'].get('f2')}); tune its retriever, then held-out against the baseline")
    with step("A4 tune", home):
        t = tune(svc, svc.ns(best), "find_products", labels, K, 2)
    if t.get("accepted"):
        svc.create_retriever(svc.ns(best), {**t["body"], "retriever_name": "find_products_tuned"})
    final = "find_products_tuned" if t.get("accepted") else "find_products"
    with step("A4 held-out", home):
        ds_h = {**labels, "queries": [q for q in labels["queries"] if q["query_id"] in held]}
        base_h = evaluate(svc, svc.ns("v0-baseline"), "find_products", ds_h, K, None)["overall"]
        win_h = evaluate(svc, svc.ns(best), final, ds_h, K, None)["overall"]
    passed = win_h["f2"] >= base_h["f2"] and win_h["f1"] >= base_h["f1"]
    rec["select"] = {"winner": best, "retriever": final, "tune": {k: t.get(k) for k in ("picked", "accepted", "heldout", "worse_families")},
                     "heldout": {"baseline": {k: round(base_h[k], 4) for k in ("f1", "f2", "ndcg10")},
                                 "winner": {k: round(win_h[k], 4) for k in ("f1", "f2", "ndcg10")}}, "gate": passed}
    print(f"  held-out F2 baseline {base_h['f2']:.3f} -> winner {win_h['f2']:.3f}; F1 {base_h['f1']:.3f} -> {win_h['f1']:.3f}: {'PASS' if passed else 'FAIL'}")

    if a.api:
        print("B1 scale with Mixpeek: export .mvs + manifest, import from the files, held-out queries on Mixpeek")
        import tempfile

        from minipeek.mvs_import import export, import_dataset
        from minipeek.push import _req

        key = os.environ["MIXPEEK_API_KEY"]
        target = f"lc-{int(time.time()) % 100000}"
        share = Path(tempfile.mkdtemp(prefix="lifecycle-"))
        with step("B1 export", home):
            ns = svc.ns(best)
            export(ns, svc.export_manifest(ns, seed=False), share)
        with step("B1 import", home):
            imp = import_dataset(share, a.api, key, target=target)
        time.sleep(3)
        with step("B1 held-out on Mixpeek", home):
            local_rank, remote_rank, errors = {}, {}, {}
            for q in ds_h["queries"]:
                loc = svc.execute(ns, final, {"inputs": q["query_input"]})["documents"]
                local_rank[q["query_id"]] = [d.get("product_id") for d in loc][:K]
                try:
                    res = _req(a.api, key, target, "POST", f"/v1/retrievers/{final}/execute", {"inputs": q["query_input"]})
                    remote_rank[q["query_id"]] = [(d.get("product_id") or (d.get("payload") or {}).get("product_id"))
                                                  for d in (res.get("documents") or res.get("results") or [])][:K]
                except Exception as e:  # recorded, never read as an empty answer
                    errors[q["query_id"]] = str(e)[:300]
        same = sum(1 for q in remote_rank if remote_rank[q] == local_rank[q])
        rec["scale"] = {"namespace": target, "import": {k: imp.get(k) for k in ("commits", "apply", "collections")},
                        "mvs_bytes": _du(share), "heldout_same_top": same, "heldout_queries": len(ds_h["queries"]),
                        "errors": errors, "local": local_rank, "mixpeek": remote_rank}
        print(f"  imported {sum(c['documents'] for c in imp['collections'].values())} documents from {_du(share)} bytes of .mvs; "
              f"held-out: {same} of {len(ds_h['queries'])} queries with the same top {K}; {len(errors)} errors")

    rec["profile"] = PROFILE
    Path(a.out).write_text(json.dumps(rec, indent=1, default=str))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
