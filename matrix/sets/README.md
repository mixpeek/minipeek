# Public input sets

Four sets in the input-set@1 schema with Mixpeek's A-1b extensions (roles, query kinds, spans), copied from the Mixpeek
monorepo's `research/manifest-evolution/datasets/suite/`. Every object names its public source URL; each file's `source`
field gives the licence:

- `audio_meetings.set.json`: AMI Meeting Corpus, meetings ES2002a-d (CC BY 4.0)
- `documents.set.json`: NIST AI 100-1 and IRS Publication 15-T 2026 (US government works, public domain)
- `newsreels.set.json`: Universal Newsreels on the Internet Archive (public domain)
- `space_entities.set.json`: NASA Image and Video Library, with Wikipedia summaries (CC BY-SA 4.0)

The products set is `examples/products/products.set.json` (Amazon Berkeley Objects, CC BY 4.0). `matrix/build.py`
rebuilds the samples from these URLs.
