# contract_before.json

The snapshot `contract_check.py --against` reads: the ten fixed lookups' results on the live listing, taken before a
change (`contract_check.py --out contract_before.json`), so a change that drops a curated card fails the check.

## 2026-12-15: one expectation updated by hand

Taken from the listing as it ran after the first 12-15 iteration. One lookup changed, on purpose:
"transcribe speech audio" expected `qwen3-embedding-0-6b` in fifth place and now expects `whisper-large-v3-turbo`.
The question asks for speech transcription. `qwen3-embedding-0-6b` is a text embedding model; `whisper-large-v3-turbo`
is a speech model, which used to sit under the API model `whisper-1`'s family card and now has a family of its own.
The rule in `contract_check.py` is unchanged.

Measured with the second iteration (minipeek's 257 questions in halves, synthetic hit@3): tuning 0.867 to 0.875,
test 0.883 to 0.900, tokens a turn 1,113 to 1,089; 40-question guard recall@5 0.988, extractor recall@5 1.0.
