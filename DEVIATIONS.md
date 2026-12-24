# Choices and deviations

## The first dots were discarded

The dots in the reference code had two faults. I found them while testing, before any final patient was run.

1. **`flow` could be answered without seeing motion.** Expanding dots left the circle and contracting dots gathered in it, so contracting clips had 1.3 times as many lit pixels at 100% coherence.
2. **Many dots moved against their label.** A dot that left came back on the opposite side with its old direction. In the last frame at 100% coherence, only about 10% of the visible dots in `flow` and half in `rot` still moved the labelled way.

`python -m src.old_dots` repeats both measurements. `src/clues.py` keeps the old dots only as a positive control.

**The fix, for all four tasks**

- Dots that follow the label take their direction from where they are now. In `rot` they move along true circles, because straight steps would drift outwards and look like expansion.
- Dots that do not follow the label keep one random direction.
- Dots move for 400 steps before the first recorded frame, so that their spread has settled. A first version used 100 steps. It was replaced before any pilot or experiment used it.
- A label 1 clip is a label 0 clip played backwards. Single frames then look the same for both labels.
- All 40 dots are inside the circle. Before, some were hidden in the corners of the square.
- The fix was made before any comparison of flow and dots with the new clips.

**Tests for clues that are not motion.** `src/clues.py` tries to guess the label from lit pixels, single frames, the average picture and the density in six regions, always on clips not used for fitting. The limit is 50 ± 3.5 points, more than four standard errors, because there are hundreds of guesses. It was set before the test was run. With shuffled frames, the healthy network must score 45 to 55%.

**Discarded pilots.** All pilots with the old dots (seeds 900 to 917 and a few earlier ones) are discarded. No pilots were run with fewer than 400 settling steps. Two debug patients (100 and 101) were used to try an early version of the fix, on the healthy side and on `flow` with `none`, `sham_flow` and `flow`. The main comparison was not looked at.

**A second version was needed.** In my first fix, every dot that left restarted at a random place, and dots were cut at the edge of the circle. The clue test then failed: at 100% coherence, the way the number of lit pixels changed over time gave the label away in `lr` (54.4%) and `ud` (54.2%), above my limit of 53.5%. Dots left gradually but came back all at once, and playing a clip backwards turned that order round. I changed the dots, not the limit:

- Dots on straight lines re-enter at the other end of their own line and keep their direction. Only expanding dots restart at a random place.
- Dots are drawn whole, centred on their position, and are not cut at the edge.

The results of the version in use are in `results/clues.json`. Its largest value is just inside the limit. It comes from comparing where the density is in the first and the last frame, which is already a rough form of motion.

## New pilots

- New pilot patients: seeds 1100 to 1115, never used before. Seed 1000 was used once to time the program with the first fix. That result was deleted without being looked at.
- The rules for the pilots are in `config.py` and `src/pilot.py`, written before the pilots were run.
- Check E: the dots coherence at which the healthy side does as well on `lr` as on `flow` at 60%. If `flow` at 60% is above 97.5% correct, percent correct cannot match the tasks. Then the ratio of the two 75% thresholds is used, rounded to 5%.
- Number of patients: the smallest multiple of 10, and at least 30, that finds a true difference of 1.5 points in 80% of made-up studies.
- `src/pilot.py` uses only the spread of flow minus dots. It never computes or prints the average, so I do not know which training was ahead in the pilots.

**Results of the pilots.** Check E uses dots at 50% coherence instead of the 30% I had planned with the old dots. The standard deviation between patients was 1.81 points, so the number of final patients stays at 30. Both are in `results/pilot/summary.json`.

## Choices my first design left open

- The label pairs are right / left, down / up, expanding / contracting, clockwise / anticlockwise.
- `damage` scores the healthy side with each damage map, because the readout there touches one column of the damaged half.
- The average gain at living and dead places uses the 9 x 9 cells that the readout sees, averaged over channels.
- The stages `far` (gate 5), `pilot` and `hardness` are extra. They never run on final patients.
- The conclusion says that a training beats its sham if the mean difference is above zero and Holm's p is below 0.05.
- To save memory, clips are stored as small integers, the first network stage runs in groups of 10 clips, and `damage` holds one test at a time. The last change came after the plan, before any final patient was saved. Recomputed pilot and debug patients gave exactly the same numbers.

## Added after the plan was fixed

These notes were written while the final patients were running, and before any final result was looked at. The plan and the settings did not change.

- **One more trial to disclose.** In an earlier trial with separate reference code, seen before the final run (12 patients, seeds 930 to 941, another corrected version of the dots), flow was ahead by 3.7 points on the unpractised tasks (standard deviation 2.2, all 12 patients). With dots practised at 30% and flow at 15% coherence, flow still led in 4 of 4 patients, by 2.0 points. PLAN.md does not mention this trial, and its sentence "I do not know which training was ahead" is true only for the pilots with seeds 1100 to 1115. No setting in the plan was chosen from it.
- **Check E stays as planned.** That trial matched the two tasks with dots at 30% and flow at 15%. My plan uses dots at 50% and flow at 60%, from the healthy-side pilot of the dots in this repository.
- **One more limit.** Flow clips contain motion in every direction, while left/right clips contain two. If flow wins, the reason may be this variety and not complexity. Separating the two needs another experiment.

## After the final run

- All 30 patients finished every stage. The run stopped and was resumed, and finished patients were skipped. The settings, the seeds and the rules did not change after the plan was committed.
- `src.conclude` was applied once. It gave row 1 of the table in PLAN.md: a consistent difference that is too small to matter by my limit, with dots slightly ahead.
- **The direction differs from the earlier trial.** The trial with seeds 930 to 941 had flow ahead by 3.7 points. It used other code and another corrected version of the dots. I have not tested which detail explains the change.
- `src/tables.py` and `tests/test_readme.py` were added after the run. They only copy saved results into the README and check them.
