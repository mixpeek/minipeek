<p align="center"><img src="docs/header.svg" alt="minipeek: build a state-of-the-art extractor for your data" width="100%"></p>

<p align="center">
  <a href="https://github.com/mixpeek/minipeek/actions/workflows/test.yml"><img src="https://github.com/mixpeek/minipeek/actions/workflows/test.yml/badge.svg" alt="tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT%20%2B%20Commons%20Clause-blue" alt="MIT with Commons Clause"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/stages-38%2F38-22c55e" alt="38 of 38 Mixpeek retriever stages">
</p>

**One job: get you to a state-of-the-art extractor for your data, and prove it.**

An extractor turns a video, image, sound or document into something you can use: where the sections are, who is
speaking, what a label says. minipeek is the rubric for building the best one: research, an answer key, a build,
training and tuning, every rival measured on the same cases, a blind test, and publishing. One command says where you
stand.

```bash
pip install minipeek
minipeek rubric case.yaml
```

```
section_roles: open at rivals
  1. criteria  PASS  fixed 2026-12-23T17:20:11Z, sha256 4be0c1a9d2f7
  2. research  PASS  9 considered (dataset, method, model, paper), 3 taken in
  3. key       PASS  61 objects in 24 independent groups, 20 held out; truth: labelled by a person
  4. build     PASS  v1 of section_roles, code 77ab03e41c9d
  5. tune      PASS  4 candidate(s) on the tuning split; finalist few-shot-reader at 0.81 labelled_span_f1
  6. rivals    FAIL  hosted vendor meta was not measured: no key: set OPENROUTER_API_KEY
               next: minipeek hosted run SPEC.yaml --go, add its rivals.yaml baselines and the others to the judge spec, and judge again
  7. decision  FAIL  tuning_finalist_only: the blind test was not read; the finalist is a tuning result only
               next: minipeek judge SPEC.yaml (reads the held-out predictions once)
  8. publish   PASS  ready: minipeek publish record/section_roles/v1 (checked by the copied rules)
```

## The rubric

Each stage has one or two commands and leaves a file. `minipeek rubric` reads those files; it runs and sends nothing.

| # | Stage | What it asks | Commands |
|---|---|---|---|
| 1 | criteria | The measure, its tolerance, the hard cases and the rivals are written down before any result, and do not change after | a file you write |
| 2 | research | Papers, models and datasets were looked at, each taken in or left out with a reason | `minipeek research papers\|models\|datasets` |
| 3 | key | An answer key that loads, says what its truth is, keeps a blind test of whole source groups, and has enough independent groups for a claim (20 by default) | `minipeek dataset`, `minipeek annotate`, `minipeek facts`, `minipeek ledger` |
| 4 | build | The extractor exists as a record: `plugin.yaml` and `run.py`, one layer or several | `minipeek author`, or your own code |
| 5 | tune | Candidates made by any method (training, fine-tuning, a paper's code, a hosted model with worked examples) are scored on the tuning split | `minipeek train`, `minipeek fit`, `minipeek tune-extractor`, `minipeek measure`, `minipeek judge --no-heldout` |
| 6 | rivals | The comparison includes what runs today, the best published specialist, and every vendor's hosted model. A vendor is measured, or absent for a reason other than a missing key. The vendor table is under 90 days old | `minipeek hosted list --live`, `minipeek hosted run`, `minipeek share` |
| 7 | decision | The finalist beats every rival on the blind test by the margin declared beforehand, read once, and the win is one the registry can list | `minipeek judge`, `minipeek choose` |
| 8 | publish | The record passes the registry's own checks, then goes to Mixpeek: private to your organization, or public | `minipeek preflight`, `minipeek publish`, `minipeek export`, `minipeek push` |

A stage that fails names the command that fixes it. Every stage is checked on each read, so one look shows all that
is missing. "State of the art" here means stage 7 passed with stage 6 complete: nothing you could have run instead
did better on cases none of the methods had seen. Stage 7 passes in one of two ways. Your candidate beat every rival
by the margin. Or nothing beat the baseline, and the record you publish is the route the tie rule picked on that
blind read (`ships:` in the case): then the baseline is the state of the art, and the record of what every other
route lost stays beside it.

## The whole path in ten commands

```bash
minipeek rubric my_case --init section_roles           # case.yaml, CRITERIA.md and research.json to fill in
minipeek research papers "video section segmentation"  # and models, datasets: what to take in, what to leave out
minipeek hosted label label.yaml --go                  # no answer key yet: one model labels in two passes, agreements only
minipeek hosted run spec.yaml --go                     # every vendor on the tuning objects, side by side
minipeek misses key.yaml out/openai.tuning.json        # how it is wrong: label, merged, split, boundary, missing
minipeek hosted record spec.yaml --vendor V --name section_roles   # the best setup as a record folder
minipeek fit key.yaml --target spans --name N --version v1   # the trained option: no outside call at run time
minipeek fit key.yaml --target spans --curve                # would more labels help? read this before buying any
minipeek judge judge.yaml                              # rivals: [out/rivals.yaml] joins every vendor; one blind read
minipeek rubric my_case/case.yaml                      # every stage, pass or fail
minipeek publish record/section_roles/v1               # private to your organization, or --public
```

A target can be made by one call, by a chain of specialty extractors, or by a trained model. `minipeek routes
catalog.yaml --have video --want sections` lists every route from what you have to what you want, found from the
types each extractor reads and writes, with cost and time per item, and `minipeek judge --table` scores them side by
side. When to decompose, where to cut, and the rule that picks the winner are in [docs/METHOD.md](docs/METHOD.md).

A hosted spec is five lines: the key, the items each object shows a model, the prompt, `shots: 8` for worked
examples, and where to write. Any other method (training, fine-tuning, a paper's code) hands `minipeek judge` its
prediction files the same way.

## What it found on a real extractor

The rubric was shaped on a customer's section-role extractor (divide a video ad into sections and name each one's
role). Seven findings from that work are now in the tool:

- **Worked examples beat prompt wording.** With the role definitions alone, ten vendors' models scored 0.55 to 0.74.
  The commonest error was a labelling convention no definition states. `shots: 8` in a `minipeek hosted` spec shows
  each object the key's answers to other tuning objects, never its own, its source group's or a held-out one's.
- **Variants of one source must stay on one side of a split.** The first split had variants of the same ad on both
  sides. A key that names each object's `source` or `family` is refused when a group straddles the blind test, and
  worked examples never come from an object's own group.
- **Show the method what the labeller saw.** The labels were made from the video; a method reading only the script
  could not tell a spoken close from a closing slate. Eight frames per object, sent as an item's `images`, removed
  most of what was left.
- **A vendor that could not be reached is a gap.** Every request carries an output limit, because a host that
  reserves each request's largest possible cost refuses the next ones without it; that refusal is waited out and
  asked again. A truly empty account ends its calls at once, and the rivals stage fails until those vendors are
  measured.
- **Your method on another model is a variant, not a rival.** The first blind test put the same recipe on two
  other vendors' models among the rivals. All three scored within a few points of each other, far ahead of every
  other method, and the candidate "lost" to itself. A judge spec now takes `variants:` (they join the candidates and
  the tuning split picks one) apart from `rivals:` (other methods the pick must beat on the blind test).
- **A score on perfect input flatters.** The development score used a reference script. On a real transcript the
  same record lost three points, nearly all on silent ads. Tune on the input the extractor will really get.
- **A vendor sees your data only on your terms.** Requests through the aggregator carry a rule that only hosts that
  do not keep or train on inputs may answer. A model with no such host is listed absent, with that reason.

## What stays fixed

- Everything is stored locally as [.mvs](https://github.com/mixpeek/mvs-format), the format Mixpeek's vector store writes.
- Mixpeek's 38 retriever stages run here, so what people find with an extractor can be one of the measures.
- A manifest exported here runs unchanged as a namespace on Mixpeek Cloud.
- Publishing uses your Mixpeek API key: your own organization by default, the public registry with an admin key.
- After install it runs on a laptop or a server with no outside service. Research, hosted rivals and publishing go
  online only when you ask.

Every command, the file formats, the local API, UI and MCP server, and the measured speed and parity numbers are in
[docs/REFERENCE.md](docs/REFERENCE.md).

## License

MIT with the [Commons Clause](https://commonsclause.com). You can use, modify and redistribute minipeek, including at work. You can't sell it: that covers charging for minipeek itself, or for a product or service whose value comes entirely or substantially from minipeek. Releases 0.1.0 and 0.1.1 stay under plain Apache-2.0.

"Mixpeek" and "minipeek" are trademarks of Mixpeek, Inc., and the license grants no right to use them. Made by [Mixpeek](https://mixpeek.com).
