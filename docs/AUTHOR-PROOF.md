# Proof: two coding agents write a shot-cut extractor from scratch

2026-12-22. minipeek f8275ed. The task is one of the functions behind a video's anatomy: every shot boundary in an
edited video, one piece per shot.

## The test

48 edited videos, built from stills of 13 public-domain films on archive.org. A builder script edited them with
hard cuts, dissolves (0.4 to 1.2 s) and fades to black, and put flashes, whip pans and exposure ramps inside shots,
none of which is a boundary. The builder placed every boundary, so the answers are exact; a dissolve's or fade's
boundary is its middle. 24 videos are for tuning, made from 7 of the films. The other 24 are held out, made from the
other 6, so no held-out picture appears in tuning. The key was frozen (`minipeek measure --freeze`) before anything
ran on it. Measure: cut F1, a cut matched one to one within 0.5 s.

The baseline is the shot-cut record Mixpeek's registry serves today (PySceneDetect's content detector, threshold 27),
run from its own pinned requirements.

## The run

Each agent got a workspace from `minipeek author init`, with an empty `run.py`, and the goal in two sentences. Each
ran under `minipeek author run` with its own command (Claude Code, Codex). Both chose their own libraries and wrote
multi-step pipelines in one record:

- Claude Code: decode, hard cuts from colour and frame differences, fades from brightness, a repair pass, frame
  alignment (ECC) to tell camera motion from a change of shot, and dissolves from shot agreement. numpy and OpenCV,
  pinned. 239 lines.
- Codex: decode with PyAV, cuts and fades, bridging short transients (a flash, a whip pan) so they are not counted,
  then dissolves from grid statistics. 138 lines.

| | tuning cut F1 | held-out cut F1 | gain over baseline | 95% interval, lower end | seconds per video |
|---|---|---|---|---|---|
| Mixpeek's current record | 0.712 | 0.660 | | | 2.4 |
| Claude Code, round 2 | 1.000 | **0.961** | 0.301 | 0.259 | 4.1 |
| Codex, round 1 | 1.000 | **0.956** | 0.297 | 0.228 | 1.3 |

Both are wins by `minipeek choose`'s rule: the margin (0.05) was declared before the held-out read, held-out was read
once per extractor, and the lower end of the paired interval over whole sources is above zero. Each record was
copied to its workspace's `chosen/` with its choice.json, and `minipeek publish --dry-run` accepts it as a private
extractor. Tuning reached 1.0 and held-out did not: the held-out films differ, which is what held-out is for.

## What the run found in the harness, fixed the same night

- The Codex command named a flag its current version does not take, and three rounds were spent on that error. The
  loop now stops at once when an agent fails and changes nothing, and the command lives in data
  (contract/local.json, `agents`).
- Both agents read the harness's state file in their workspace, which named the full key's path. Their transcripts
  show neither opened the key. The state now lives in the store, outside the workspace.

## Not done

- The real private publish. It needs a key for a non-admin test organization, which is waiting on its card step, and
  Mixpeek's upload route does not yet echo the visibility it was asked for, so minipeek sends no files until it does.
- A seal that does not rely on the agent: both agents ran with full access to this machine. A sandbox that cannot
  read the full key is the stronger form.
- The test is built, so its truth is labelled `source`. It describes edited stills with synthetic motion, not
  filmed footage or ads.
