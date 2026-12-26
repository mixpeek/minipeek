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

Split the baseline's misses by kind: `minipeek misses KEY PREDICTIONS [--slices slices.json]`. For spans it names
each key span right, wrong_label, merged (one predicted span covers several key spans), split, boundary or missing,
and counts the predicted spans that matched nothing. Then by slice (with and without speech, short and long).

Decompose **where the errors are**, and only there:

| What the errors show | What to try |
|---|---|
| Spans are merged where the key cuts | The key cuts by a field the method was never asked for. Ask for that field (the richer representation the labels were made with) before building anything |
| The labels are right and the boundaries are off | Take boundaries from measured events (cuts, line edges, pauses); keep the model for naming |
| One field is wrong and it has a narrow, measurable job | A specialist for that field, judged on its own key |
| A slice fails for lack of evidence (no speech, small text) | An extractor that supplies that evidence as a field |
| Errors are spread evenly and small | Do not decompose; improve the recipe or train |

On the first case this method was shaped on (sections of short video ads), the best one-shot route got 164 of 188
sections right, named 2 wrong, merged 8, misplaced 7 and missed 7. Snapping its boundaries to measured line edges
changed nothing: they were already there. The merges were the finding. The labeller had given every section a kind
as well as a role, so a testimonial followed by a demonstration was two sections, and the recipe had asked for the
role alone.

Asking for the kind was then tested, and it taught the second half of the rule. The model stopped merging (8 to 1)
and started cutting where the key does not (0 to 7 split, unmatched predictions 22 to 41): the key cuts the body in
about one item in eight, and a rule stated in words is applied far more often than that. The score fell five points.
A second step with no number in it, joining neighbouring spans of that label, recovered the loss and a little more.

So, before telling a method to do something the key does:

- **Count how often the key does it.** A rare structure stated as a rule is over-applied.
- **Run `minipeek misses` again after every change.** A fix that moves errors from one kind to another shows there
  and nowhere else.
- **Prefer a correction step with nothing fitted** over a threshold tuned on the same cases.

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

### Price a route's ceiling before paying for it

Give a route's later steps perfect input from the key and score what comes out. That is the most the route can
reach. On the first case, a route that named a role for every script line and then decoded whole sections topped out
at 0.84 with every line named right, under the one call's 0.86, because lines were too coarse to carry the edges. It
was dropped before a single paid call.

### Say the ceiling beside every score

Two labelling passes that agree on 95% of spans put the ceiling at 0.95, and a route at 0.88 is seven points from
done. When one question inside the target is rare and the labeller itself is unsure of it (here: whether a selling
body is one section or three), score the target at two levels, with and without that question, and judge on the
level the labeller is sure of.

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

`minipeek judge` applies rules 1 to 3 and names the route to run as `ship`, whether or not the finalist won.

### What two blind reads on the first case showed

- **The plain call belongs among the variants from the start.** Worked examples lifted every model by ten points
  or more on development objects that came from one source. On unseen sources the same model with definitions and
  frames only, and no examples, scored the same as with them (0.84 and 0.85 on 26 groups). A recipe's gain measured
  on one source is a gain on that source.
- **A lead on the tuning split smaller than its own interval does not carry over.** The variant picked on 62
  development objects (0.85 against 0.82, interval crossing zero) was the worse of the two on the blind test.
  Among variants that close, pick the simpler one.
- **A trained local model was a real route, and behind.** With no outside call it reached 0.71 where the one call
  reached 0.84; the earlier local methods reached 0.42 and 0.58. The method kept its number, its cost (nothing per
  item) and its time beside the others, which is what a later decision about labels or scale needs.

### What the third blind read showed: answer first, label after

- **Run the same recipe on every frontier model you can reach.** Worked examples added nothing on one model and
  about three points on another whose one-shot scored the same. A recipe is judged per model, and its control is
  that model's own one-shot.
- **Make every arm answer before the labels exist.** Pick fresh objects from unused sources, have the candidate and
  each baseline predict them, write the win rule down, and only then buy the labels. No arm can have been shaped by
  the test, and the labels are the only thing paid for. On the first case this turned a lead of four points with an
  interval touching zero on 28 objects into a win on 149: 0.880 against 0.853 for the same model's one-shot
  (interval +0.012 to +0.045) and 0.829 for the other model's (+0.028 to +0.077).
- **A small blind set that has been read several times still earns its keep as a pointer.** It said where to look;
  the fresh set said whether it was true. Size the fresh set from the pointer's interval: a lead of four points
  needed about 150 independent groups.

### What two sealed repeats showed: a small lead needs a bigger set

The first case's recipe was then sealed and read twice more, each time on 150 fresh objects from unused sources,
with every arm's answers hashed before the labels existed and one rival named in advance.

- **The lead was real in direction and smaller than first measured.** Against the same model's one-shot the recipe
  led by +0.028, then +0.029, then +0.018. The first two intervals sat above zero; the third ran from -0.001 to
  +0.037 and the declared rule read "no win". Two other targets behaved the same way: the worked-example arm scored
  highest each time and its margin over the best single call stayed between +0.01 and +0.03.
- **Size the set for the margin you expect, before buying labels.** On these targets 150 independent groups
  resolve a span-score margin of about +0.03 and an accuracy margin of about +0.07. A lead of +0.02 needs several
  times as many groups. If the set cannot be that large, declare in advance that the recipe ships only when it
  wins, and ship the single call when it does not.
- **Name one rival in the rule.** A rule with four rivals, one of them the same recipe on another model, read
  "no win" for a recipe that beat both single calls. The acceptance question is whether the pipeline beats the best
  single call; write that comparison down and report the rest beside it.
- **A sealed set is spent after its read.** Each repeat used new sources. Rereading a spent set with a changed
  rule gives a pointer only.

### A measured run names its model

The first case's winning arm was reported under the wrong model. It ran through a command under an account with no
model named, the account's own model answered, and that model had changed between the development runs and the blind
run. The scores were sound; the name on them was wrong, and the shipped record pinned no model at all.

`minipeek hosted run --go` and `minipeek hosted record` now refuse a command route with no model named
(`models: {vendor: <model id>}`). The plan without `--go` still prints. When a result is surprising, check the
model each call's own log names before reporting it.

## 8. The trained option

A model trained on your data is always one of the routes:

- **Teacher labels.** Label a few hundred unlabelled items with the best hosted route (`minipeek hosted label`, two
  passes, agreements only).
- **Student.** Train a small model on frozen features (`minipeek fit`, `minipeek train`). For spans,
  `minipeek fit KEY --target spans` labels each time step from where it falls and what the picture shows, then
  decodes whole spans in an order and with lengths seen in training. It runs with no outside call.
- **Learning curve before more spend.** `minipeek fit KEY --target spans --curve` trains on several label counts
  (folds by source group, several draws), stores nothing and says whether the curve is flat or rising against the
  spread between draws. Stop when it is flat below the bar you set in the criteria: a flat curve means the model or
  what it reads is the limit, and more labels will not move it.
- **What the first case showed.** A step model on position and pictures was flat from 30 labelled objects on. Three
  hundred more objects labelled by the best hosted call, more picture dimensions and the spoken words each left it
  inside the spread between draws, and nearly all of its misses were boundaries. The curve cost nothing and replaced
  a paid labelling run.
- **A committee is a route too, and it is scored like one.** Several readers of the same object, merged with no
  parameter, looked better in development and landed inside the noise on blind data. Register the merge before the
  blind read and expect the best single reader to be hard to beat.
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
