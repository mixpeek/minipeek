# Keeping the registry cards current on Mixpeek itself

Ethan, 12-08 08:13: keep the models in the retriever up to date with the registry using Mixpeek's own platform
rather than `sync.py` run by hand or an outside cron. This note covers what Mixpeek can do today, the one piece it
can't, and the choice that needs Ethan.

## Checkable now

`tests/test_registry_fresh.py` rebuilds every card from the catalog and fails on any card whose model differs:
a licence, a size, a status, or a model added or dropped. It checks against the live discovery API and, when a
mixpeek checkout is present (`MIXPEEK_REPO`), against `server/shared/inference/catalog/generated/models.json`.
The fields minipeek's evidence decides (wins, losses, runs, the measured sentence) are left out. The
`registry-fresh` workflow runs the test daily at 09:23 UTC. A wrong licence on one card fails both checks (tried
12-08).

## What Mixpeek already has

- **Watching the catalog.** A bucket sync with the `http_api` provider polls a JSON endpoint and makes one object per
  item (`items_path`, `item_id_field`), with optional paging. Pointed at
  `GET /v1/discovery/models?view=full&limit=500` (items `models`, id `id`) and `GET /v1/discovery/stages`, it
  watches the catalog. The catalog changes only when a server image ships, since `generated/models.json` is built
  into it. With `reconcile.on_update`, `on_delete` and `re_extract_on_update` set, a changed or removed item flows
  through to the collections the bucket feeds. Not yet tried: whether `on_update` notices a changed body for
  `http_api` (it sets no `md5_hash` and no modified time unless `item_modified_field` names one).
- **Re-processing.** Triggers can re-process a collection from its sources (`collection_trigger`) on cron or interval,
  or when documents are added or updated (`event`).
- **Evidence.** minipeek writes run evidence as bucket objects (`minipeek.registry.record`), so a new run is already
  a platform event.

## What it doesn't have

A card is a catalog record with search text derived from it: size words ("under 100 MB, small, tiny"), licence words
("licensed apache-2.0, commercial use"), the plain words for each stage's job (`STAGE_WORDS`), and what pairs with
what (each stage's models). The climb's scores depend on these: the stage words took stage choice from 0.80 to 0.95
hit@3 on 12-08. A passthrough extraction copies fields. It can't compute that text, and no existing extractor or
mapping can. So the sync can bring in raw catalog records, but not cards.

## The choice (needs Ethan: new capability in the platform needs his approval)

1. **The catalog carries the card text.** Mixpeek's catalog build (`build.py`, which writes `generated/models.json`)
   writes a `search_text` field per model and stage, using the same derivation as `catalog.py`. Discovery serves it
   with `view=full`, the `http_api` sync maps it onto the card, and passthrough indexes it. No new endpoint or
   primitive: one more field in an existing response, in a module owned by the catalog's owner. **Recommended.**
2. **A card extractor.** A `registry_card` extractor in `engine/extractors/` computes the text at ingest. This is a
   new extractor in the engine.
3. **Raw fields only.** Climb again over the discovery API's own fields, with no derived text. This needs nothing new,
   but it gives up most of what the card words gained, which I'd expect to cost 0.05 to 0.10 hit@3 (not measured).

Whichever is chosen, evidence (wins and losses) stays with `sync.py` until it can join the cards on Mixpeek. Until
then, the daily test makes staleness visible.
