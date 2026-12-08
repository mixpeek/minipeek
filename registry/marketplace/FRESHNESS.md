# Keeping the registry cards current on Mixpeek itself

Ethan, 12-08 08:13: keep the models in the retriever up to date with the registry using Mixpeek's own platform.
Ethan, 12-08 11:47, picking option 1 below: "Ok do that - also there shouldn't be any inference here".

## How it works

1. **The catalog writes the cards.** `server/shared/inference/catalog/cards.py` in mixpeek is the one derivation:
   size and licence words, the plain words for each stage's job (`STAGE_WORDS`), what pairs with what, and the
   "Measured by minipeek" sentence. It is standard-library string work, so the same catalog gives the same bytes
   (checked across hash seeds). `build.py` writes each model's `card` and `search_text` into
   `generated/models.json`. `registry/marketplace/_cards.py` here is a byte-for-byte copy for offline builds.
2. **Discovery serves them flat.** `GET /v1/discovery/models?view=card` returns one flat card per model, and each
   item of `GET /v1/discovery/stages` carries `key` and `search_text`. They are flat because an `http_api` sync maps
   an item's top-level fields and drops nested objects.
3. **Two http_api bucket syncs carry them into the listing** (`native_sync.py`, spec in `native_sync.json`). Each
   maps the card's fields onto the bucket `model_registry_cards` and `search_text` onto `card`, the field the
   retriever searches. They poll daily with `reconcile` `on_update`, `on_delete` and `re_extract_on_update`, so a
   changed card is rewritten and its document re-processed, and a model that leaves the catalog leaves the listing.
   `re_extract_on_update` is the re-processing, so no separate trigger is needed.
4. **minipeek's runs enter through the catalog's write-back.** `writeback.py` turns the registry's evidence bucket
   into `catalog/evidence/minipeek/<model_id>.json` (kind `minipeek_matrix`, aggregate scores only), the slot
   f021f1beb49 made for it. Without the measured sentence, real-use hit@3 fell from 0.47 to 0.41 locally. Stage
   runs (feature_search, rerank) stay in the bucket, since the catalog holds records for models only. Dropping them
   from the stage cards changed no score.

The catalog changes when a server image ships, so a card reaches the listing at most a day after its deploy.

## The gap on_update had

`reconcile.on_update` never noticed a changed body on an `http_api` sync. With no `item_modified_field`, both sides'
modified time is None, which the sync reads as unchanged; it then compares source metadata, and http_api items had
none, so it compared `{}` with `{}` and skipped the item on every pass. Fixed in the same mixpeek change: each item
now carries `metadata.http_api_item_sha256`, the hash of its body, so a changed body is a changed hash
(`clients/providers/http_api/sync_provider.py`, with tests). An existing http_api sync with `on_update` set refreshes
its metadata once on its next pass.

## No inference on the path

`no_inference.py` checks the listing's manifest, `native_sync.json` and, with a key, what Mixpeek runs for the
listing: no extractor but passthrough, only lexical and filter stages, no config key naming a model, a serve app or
an LLM, sync sources on `/v1/discovery/` only and mapped from the item. `tests/test_registry_no_inference.py` runs
it with negative controls (a text extractor, a rerank stage, a dense search, an `inference_name`, a
natural-language filter, a sync on another URL: each is caught). Live on 12-08: no problems.

## Checkable

`tests/test_registry_fresh.py` fails when a card differs from the live discovery API or from `generated/models.json`,
when `_cards.py` differs from mixpeek main's `cards.py`, or when what discovery serves differs from what the copy
derives. The `registry-fresh` workflow runs it daily at 09:23 UTC.

## Switching over

The cards in the bucket today were written by `sync.py`. Once the mixpeek change is deployed:

```bash
MIXPEEK_API_KEY=... python3 registry/marketplace/native_sync.py            # connections and syncs
MIXPEEK_API_KEY=... python3 registry/marketplace/native_sync.py --status   # synced vs hand-written cards
MIXPEEK_API_KEY=... python3 registry/marketplace/native_sync.py --retire-hand-written
MIXPEEK_API_KEY=... python3 registry/marketplace/publish.py --confirm-only # scores on Mixpeek
```

After that, `sync.py` is retired for cards. `writeback.py` then a catalog build carries new runs.
