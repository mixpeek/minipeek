# Replay probe on Mixpeek Cloud, 2026-12-10

An early run of `scripts/replay.py` ahead of the full replay (dated 12-17), to find where minipeek's answers differ
from Cloud's before an app's recorded calls are replayed. The session records 11 calls on minipeek that start no
extraction: create a namespace, a bucket, a passthrough collection and one object; read the object, list the
objects, read the collection, validate a payload against the collection schema, distinct values, typeahead, and
the object's decomposition tree. The same calls were replayed on api.mixpeek.com in a scratch namespace that was
deleted afterwards.

**Result: 2 of 11 answers equal** (schema/validate and typeahead).

## What differs

1. **Fields Cloud returns that minipeek leaves out.** This accounts for most of the count. A namespace answer
   carries 37 keys minipeek omits (`budget`, `tiering`, `object_count`, `payload_indexes`, and others); a
   collection 45 (`lifecycle_state`, `indexing_status`, `schema_validation`, `trigger_id`, `index_map`, and
   others); a bucket 25; an object 10 (`status`, `consistency`, `document_count`, `lifecycle_state`, and others).
   Most hold null or a default on a new resource. The durable fix is one mechanism: fill every answer from the
   response model in Mixpeek's `openapi.json` (each missing property at its schema default, or null), rather than
   adding fields route by route. Planned with the 12-17 replay.
2. **Pagination of object lists.** Cloud answers `page`, `page_size`, `total_pages`, `next_page`,
   `previous_page` and `next_cursor`, with `total` null. minipeek answers `limit` and `offset` with a count.
3. **A new object's documents.** After one object is created in a bucket with a passthrough collection, and no
   batch is submitted, Cloud's decomposition tree shows 1 document and minipeek's shows none. Cloud's object
   create documentation says an object stays PENDING until a batch, so the source of Cloud's document is still to
   be found. The collection answer's `trigger_id`, absent in minipeek, may be the cause. To be explained before
   12-17, since it changes what an app sees right after a write.
4. **Small shape differences.** `query_info.collection_id` on distinct is minipeek's only. An object's empty
   `metadata` is minipeek's only. A namespace's `mode` is null on Cloud. A new Cloud namespace lists 3 feature
   extractors and 31 payload indexes, and minipeek lists none.

## How equality is judged

`scripts/replay.py`: same status, and the same JSON after mapping each id the two hosts minted differently, with
times and durations left out and numbers compared to 4 places. A key present on one side only is a difference,
including a key whose value is null.

## Second run: answers filled from Cloud's response models

`minipeek/fill.py` now fills every success answer from its route's response model (item 1 above). The same probe
again gives 2 of 11 equal, with far fewer differences per call. Measured as differing keys per call:

| call | before | after |
|---|---|---|
| create namespace | 37 | 5 |
| create bucket | 26 | 16 (all inside `bucket_schema.properties`: Cloud answers each property's default, description, enum, examples, items, properties and required) |
| create collection | 45 | 9 |
| create object | 10 | 5 |
| list objects | 20 | 11 |
| get collection | 45 | 12 |

What is left is values minipeek must compute, route by route: counts (`document_count`, `retriever_count`,
`taxonomy_count`, `vector_count`), a collection's `input_schema` and `output_schema`, `lifecycle_state`,
`soft_delete`, `source_details`, `consistency`, Cloud's page-based pagination, a namespace's default
`feature_extractors` and `payload_indexes`, and item 3 above. These are the 12-17 work.

## Item 3, explained

Cloud stores each object as a point in its bucket's internal collection, `mvs_bucket_<bucket_id>`, and the
decomposition tree lists that collection first (`is_bucket_collection: true`, depth 1, one document) before any
batch runs. minipeek keeps objects the same way and now lists it the same way. Still to check on Cloud: the depths
it gives the extracted collections once a batch has run (minipeek keeps them at 1 and up, beside the bucket
collection).

## Where it ended on 12-10: 10 of 11 equal

Matched value by value against Cloud's own answers (`replay.py --keep-answers`): objects (status, lifecycle,
document_count, the create-time consistency note, no empty metadata), object-list pagination and stats, new-bucket
counts, distinct's empty query_info, the tree's bucket collection, collections (counts, lifecycle, input_schema,
source_lineage, indexing status on reads, Cloud's passthrough output_schema), and a new namespace's defaults (three
declared extractors, 31 system payload indexes, the vector inference map, mode null), answered only, so a stored
namespace and its exported manifest keep what was declared.

| run | equal |
|---|---|
| first probe | 2 of 11 |
| answers filled from response models | 2 of 11 (differing keys per call down by 80 to 90%) |
| objects, buckets, distinct, tree | 2 of 11, 6 calls down to 1 or 2 keys |
| collections | 8 of 11 |
| namespaces | **10 of 11** |

The one left is a new namespace's `budget`: Cloud answers the organization's spend limits (daily and monthly, and
what is spent), which come from the organization's billing settings and not from the API. minipeek has no
organization billing (docs/PARITY.md), so this stays a known difference unless the recording's organization
limits are given to minipeek.
