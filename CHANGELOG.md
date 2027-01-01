# Changelog

## 0.3.0 (unreleased)

### Breaking

- `traverse_edge` `follow: lineage` walks each hit up its recorded source documents to `target_collection_id`, as
  Mixpeek does. Before, it matched on `root_object_id`, so every shot of a video collapsed into the first shot, and a
  collection made straight from the bucket was reached as if it were an ancestor. A hit whose chain does not reach
  the target is now dropped. The ads example derives `ad_segments` from `ad_whole`, so `segment_to_ad` still returns
  each ad.
- `return_presigned_urls: true` now turns a document's local media file into a link to this server,
  `http://<host>/minipeek/media/<namespace_id>?ref=<file>`, as Mixpeek returns a signed URL. Before, minipeek
  ignored the flag and returned the stored path. A client that passed the old value to `/ui/media?ref=` should read
  the new `<field>_ref` (for example `image_url_ref`), which keeps the stored path. Set `MINIPEEK_PUBLIC_URL` when
  callers reach minipeek through a proxy, so links name the address they can load.

### Faster with a large library

- `/ui/media` reads a namespace's rows once per change instead of once per file served. On a 6,700-photo library,
  24 thumbnails went from 58 s to 0.24 s.
- A restart reads each namespace's checkpoint and the commits written after it, instead of every commit since the
  namespace began. Checkpoints live in `<plane>/.checkpoints/` beside the namespaces, so the store stays plain
  MVS v2 for any other reader. Deleting them costs one full read.
- Upload many objects in one call (`POST /v1/buckets/{bucket}/objects/batch`) when importing a library: each
  single-object upload is one commit in the write log.

### Added

- `traverse_edge` `collapse_score: sum_per_search` (lineage mode): an ancestor scores the sum of each search's best
  contribution among its hits, so a shot found in frames and in shot_text outranks one found in frames alone, and two
  frames of one shot never add. Needs `feature_search` with `include_attribution: true` before it.
- `multimodal_extractor` `read_exif`: a still's capture time, place, pixel size and camera as document fields.
- A running batch reports Mixpeek's `BatchProgress` (processed, total, percent, throughput, time left).
- `/ui/media` serves every media field an extractor writes, so a video's frame in `thumbnail_url` loads.
- A document query reads its document from `document_ref`, as Mixpeek's does.
- The rubric, routes, hosted models as rivals (`minipeek hosted`), a trained span model (`minipeek fit --target
  spans`), `minipeek judge`, publish preflight, and held-out splits that stay unseen. See `docs/REFERENCE.md`.
- mvs-format 0.2 is the store library: every vector kind is stored and searched as its own.

### Removed

- `watermark`, `sql`, `simulate` and `import-signals`, which no rubric stage needs.

## 0.2.1 (2026-12-16)

See the GitHub release.
