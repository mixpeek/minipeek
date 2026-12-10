"""image_extractor's regions option: the whole image plus a 3x3 grid of half-size crops, one document each with its
region and box, so a small logo is found in a big image (a customer's evaluation: crops halve false positives)."""
import base64
import io

from PIL import Image

from minipeek.extract import region_crops
from minipeek.service import Service

M = """version: '1.0'
namespaces: [{name: rg}]
buckets: [{name: pics, namespace: rg, schema: {properties: {image: {type: image}}}}]
collections:
- {name: regions, namespace: rg, source: {type: bucket, bucket: pics},
   feature_extractor: {feature_extractor_name: image_extractor, version: v1, input_mappings: {image: image},
     parameters: {regions: {grid: 3, size: 0.5}}}}
"""


def test_regions_make_a_document_per_crop(home):
    b = io.BytesIO()
    Image.new("RGB", (400, 200), "white").save(b, "PNG")
    crops = region_crops(b.getvalue(), {"grid": 3, "size": 0.5})
    assert [c[0] for c in crops][:3] == ["0,0", "0,1", "0,2"] and len(crops) == 9
    assert crops[4][1] == {"x1": 0.25, "y1": 0.25, "x2": 0.75, "y2": 0.75}
    svc = Service()
    assert svc.apply_manifest(M)["success"]
    ns = svc.ns("rg")
    svc.create_objects(ns, "pics", [{"blobs": [{"property": "image", "type": "image",
                                                "data": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}]}])
    assert svc.create_batch(ns, "pics", {"auto_submit": True})["status"] == "COMPLETED"
    docs = ns.rows("collections", ns.find("collections", "regions")["collection_id"])
    assert len(docs) == 10 and docs[0]["region"] == "whole" and "region_box" not in docs[0]
    assert {d["region"] for d in docs[1:]} == {f"{x},{y}" for x in range(3) for y in range(3)}
    assert len({d["root_object_id"] for d in docs}) == 1 and all(d["_vectors"] for d in docs)


def test_tile_grid_is_clouds(home):
    from minipeek.extract import tile_grid

    b = io.BytesIO()
    Image.new("RGB", (1200, 600), "white").save(b, "PNG")
    tiles = tile_grid(b.getvalue(), {"cols": 3, "rows": 2})
    assert [i for i, _ in tiles] == list(range(7))
    assert Image.open(io.BytesIO(tiles[0][1])).size == (640, 320) and Image.open(io.BytesIO(tiles[1][1])).size == (400, 300)
    svc = Service()
    assert svc.apply_manifest(M.replace("regions: {grid: 3, size: 0.5}", "tile_grid: {cols: 2, rows: 2}"))["success"]
    ns = svc.ns("rg")
    svc.create_objects(ns, "pics", [{"blobs": [{"property": "image", "type": "image",
                                                "data": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}]}])
    assert svc.create_batch(ns, "pics", {"auto_submit": True})["status"] == "COMPLETED"
    docs = ns.rows("collections", ns.find("collections", "regions")["collection_id"])
    assert sorted(d["tile_index"] for d in docs) == [0, 1, 2, 3, 4] and len({d["frame_key"] for d in docs}) == 1
