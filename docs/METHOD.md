# The method: from a wanted representation to the best way of making it

You say what you want as a **representation**: a named set of typed fields, with an answer key. minipeek compares
every way of making it, from one call of a hosted frontier model to a chain of specialty extractors to a trained
model, on the same cases, and keeps the numbers of the ways that lost. The winner is a **route**, with its accuracy,
its cost per item and its time per item.

This page is the rule book. The commands are in the [README](../README.md).

## 1. Declare the representation

- Its schema: the fields and their types (`spans: json`, `label: string`, ...).
- Its answer key, with whole source groups held out as the blind test (`minipeek hosted label`, `minipeek annotate`,
  `minipeek dataset`).
- Its criteria, written before any result: the measure and tolerance, the margin, what a group is, the hard cases
  (`minipeek rubric FOLDER --init NAME`).

Every extractor, single or multi-stage, declares the fields it reads and the fields it writes in its `plugin.yaml`.
That is all composition needs. An extractor fits wherever every field it reads is present with the same type.

## 2. Run the one-shot baseline first

One call of a frontier model that reads the raw input and writes the target is the baseline every other route must
beat. Give it a fair recipe: the definitions, worked examples from other source groups (`shots:`), and the evidence
the labels were made from (`frames:` for a video). Run every vendor (`minipeek hosted run`), on the input the
extractor will really get, not on a reference copy of it.

## 3. Read the errors before deciding to decompose

Split the baseline's misses by kind. For spans: wrong label on a found span, a boundary too far off, a span missed,
a span invented. For values: by field. Then by slice (with and without speech, short and long, each source group).

Decompose **where the errors are**, and only there:

| What the errors show | What to try |
|---|---|
| The labels are right and the boundaries are off | Take boundaries from measured events (cuts, line edges, pauses); keep the model for naming |
| One field is wrong and it has a narrow, measurable job | A specialist for that field, judged on its own key |
| A slice fails for lack of evidence (no speech, small text) | An extractor that supplies that evidence as a field |
| Errors are spread evenly and small | Do not decompose; improve the recipe or train |

On the first case this method was shaped on (sections of short video ads), the best one-shot route found 164 of 188
sections with the right role, named 2 roles wrong, and missed or misplaced 22 on boundaries. Naming had nothing left
to gain; boundary placement had about seven points.

## 4. Choose the split points

Cut a route where one of these holds:

- **Another target needs the same intermediate.** A timeline of a video (cuts, timed words, text on screen, sound
  changes) serves every target that reasons about time. Build it once; `minipeek routes --want A B` counts a shared
  step once in the cost.
- **The narrow job has its own truth.** Cut times, word timings and text on screen can each be scored alone. A step
  whose output cannot be scored alone should stay inside a larger step.
- **The modality changes.** Pixels to events, audio to words, events to meaning.

Do not cut where the next step would need to see what the cut threw away.

## 5. Judge each specialist on its own job

A specialist is an extractor with its own representation and its own key. It goes through the same rubric against the
best model for that narrow job. A route is only as good as its weakest step, so a step that has not been judged alone
is reported as unjudged in the route's row.

## 6. List the routes and score them all

    minipeek routes catalog.yaml --have video --want sections --judge

prints every route from what you have to what you want as candidate entries for a judge spec: the one call, each
decomposition, each trained model. Then:

- **Variants of one method** (the same recipe on another model) go under `variants:`. The tuning split picks one.
- **Different methods** are separate candidates. The one picked on tuning meets the rivals on the blind test; the
  others are scored in the same single read and kept as `also_read`.
- Every row carries `cost_usd_per_item` and `seconds_per_item`. A hosted run writes both; a record run through
  `minipeek hosted rerun` can be timed the same way.

`minipeek judge spec.yaml --table` prints one row per route.

## 7. The rule that decides the winner

Declared in the criteria before the blind read:

1. A route **wins** when it beats the one-shot frontier baseline and every other rival on the blind test by the
   margin, with the paired interval's lower end above zero, on at least 20 independent groups.
2. Routes **within the margin** of each other are a tie on accuracy. Among tied routes, ship the one that is cheaper
   per item; if cost is also close, the one that depends on no outside service.
3. If nothing beats the one-shot baseline, ship it, and record what each other route lost and why. That record is the
   starting point when a new model or more labels arrive.
4. A hosted route is measured again when its vendor table is over 90 days old.

## 8. The trained option

A model trained on your data is always one of the routes:

- **Teacher labels.** Label a few hundred unlabelled items with the best hosted route (`minipeek hosted label`, two
  passes, agreements only).
- **Student.** Train a small model on frozen features (`minipeek fit`, `minipeek train`); for spans, label each time
  step and decode whole spans in an order seen in training.
- **Learning curve before more spend.** Train on 100, 200 and 400 items. Stop when the curve is flat below the bar
  you set in the criteria.
- The student is scored against the same key as every other route and cannot see the blind groups.

## 9. What a route costs, and what caching saves

Report these per row, and say which savings apply:

- **Content-keyed results.** A step's output is keyed on the item's content and the step's version, so an item seen
  again costs nothing.
- **Shared intermediates.** One timeline serves every target that reads it.
- **Variants of one source.** Segments shared by variants of one source are extracted once.
- **Prompt caching and batch pricing.** A recipe's fixed prefix (definitions and worked examples) is the same for
  every item; vendors price a cached prefix and a batch lower than a single live call.

## 10. Composition

A pipeline is one extractor: it reads what its steps read and do not make themselves, and writes everything they
write. So a pipeline can be a step of another pipeline, and `minipeek routes --readers REPRESENTATION` lists every
extractor, single or multi-stage, that can run on a representation. `minipeek routes --compose STEP... --name N`
writes a route as one record folder, published and judged like any extractor.
