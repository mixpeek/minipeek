# Decompose a video by target keys

`minipeek resolve` plans a decomposition from what you want to end up with, picks each step by measured quality and
cost, and writes the manifest. Nothing here is hand-wired: change the targets and the manifest changes.

```bash
export MINIPEEK_PLUGINS=examples/ad-decomposition/plugins   # the typed plugins
minipeek resolve examples/ad-decomposition/functions.yaml --reachable          # every level a video can reach
minipeek resolve examples/ad-decomposition/functions.yaml --weights W.json \
    --target 'beat>line' --target 'beat>face@face' --target 'beat@clap' -o plan.yaml
python examples/ad-decomposition/run.py videos.json --manifest plan.yaml --namespace plan
```

- A **target** names a level by its path (`beat>line`: the spoken lines inside each beat) and, after `@`, an index on
  it (`beat@clap`: a CLAP vector on every beat).
- A **level** is a set of pieces, each its own document with its own clip and lineage to its parent, so the next
  function runs on it.
- An **index** is a vector on a level's pieces, never a level: it is written as a collection with one document per
  piece.
- **Functions** come from the built-in extractors, the plugins in `plugins/` (each declares `reads`, `writes` and
  `pieces` in `@extractor`), and the LLM functions in `functions.yaml` (a prompt, the keys it reads, an output schema;
  its spans become pieces through `span_clips`).
- **Weights** (`--weights`) give each function its measured `quality` (0 to 1), `seconds_per_min` and `usd_per_min`.
  A chain scores the product of its steps' qualities, then the sum of their cost. An unmeasured step counts 0.5.

`videos.json` is a list of `{"path", "asset_id"}`. The LLM functions need `GEMINI_API_KEY`; a video over Gemini's
inline size is sent as a 720 px analysis copy.
