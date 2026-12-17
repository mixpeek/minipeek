# Decompose a video from a spec

minipeek has no functions of its own. You write what you want a video broken into (`spec.yaml`): each level, what it
must be (the type of data it reads and writes, whether it makes pieces) and a few words about it, or a question for an
LLM with the list of values it may answer. `minipeek resolve` asks the Mixpeek model registry's retriever for every
function whose contract fits each level, plans the chain, and writes a manifest whose `extractors:` name each function
by its registry record. Applying the manifest fetches each function's code from its record (checked by its sha256),
installs its pinned requirements into an environment of its own, and runs it.

```bash
minipeek resolve examples/ad-decomposition/spec.yaml -o plan.yaml                        # plan by the registry's ranking
minipeek resolve examples/ad-decomposition/spec.yaml --measure videos.json -o plan.yaml  # plan by what scores best on yours
python examples/ad-decomposition/run.py videos.json --manifest plan.yaml --namespace plan
```

- A **level** is a set of pieces, each its own document with its own span and lineage to its parent, so the next
  function runs on it (`from: scene` reads each scene). A level that `adds_to` another adds keys to its pieces.
- **Candidates** come from the registry only: records with a `function` block (their contract, pinned requirements and
  code). A level nothing fits is reported unmet; there is no fallback.
- **Measuring** (`--measure`, with a `truth:` block): each candidate for a level the truth covers runs on your videos on
  its own and is scored by cut F1 against your spans; the plan takes the best, then the cheapest. Unmeasured
  candidates keep the retriever's order for the level's words.

`videos.json` is a list of `{"path", "asset_id"}`. A level asked as a question needs the key of the provider behind
the spec's `llm` (`GEMINI_API_KEY` for a Gemini record).
