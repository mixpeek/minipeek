# Changelog

## 0.3.0 (unreleased)

### Breaking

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
