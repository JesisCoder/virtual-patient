# Choices and deviations

## The first dots were discarded

The dots in the reference code had two faults. I found them while testing, before any final patient was run.

1. **`flow` could be answered without seeing motion.** Expanding dots left the circle and contracting dots gathered in it, so contracting clips had 1.3 times as many lit pixels at 100% coherence.
2. **Many dots moved against their label.** A dot that left came back on the opposite side with its old direction. In the last frame at 100% coherence, only about 10% of the visible dots in `flow` and half in `rot` still moved the labelled way.

`python -m src.old_dots` repeats both measurements. `src/clues.py` keeps the old dots only as a positive control.

**The fix, for all four tasks**

- Dots that follow the label take their direction from where they are now. In `rot` they move along true circles, because straight steps would drift outwards and look like expansion.
- A dot that leaves the circle restarts at a random place inside it. The other dots keep one random direction.
- Dots move for 400 steps before the first recorded frame, so that their spread has settled. A first version used 100 steps. It was replaced before any pilot or experiment used it.
- A label 1 clip is a label 0 clip played backwards. Single frames then look the same for both labels.
- All 40 dots are inside the circle. Before, some were hidden in the corners of the square.

**Tests for clues that are not motion.** `src/clues.py` tries to guess the label from lit pixels, single frames, the average picture and the density in six regions, always on clips not used for fitting. The limit is 50 ± 3.5 points, more than four standard errors, because there are hundreds of guesses. It was set before the test was run. With shuffled frames, the healthy network must score 45 to 55%.

**Discarded pilots.** All pilots with the old dots (seeds 900 to 917 and a few earlier ones) are discarded. No pilots were run with fewer than 400 settling steps. Two debug patients (100 and 101) were used to try an early version of the fix, on the healthy side and on `flow` with `none`, `sham_flow` and `flow`. The main comparison was not looked at.

**Open problem: the clue test failed.** At 100% coherence, the way the number of lit pixels changes from frame to frame gave the label away in `lr` (54.4%) and `ud` (54.2%), above my limit of 53.5%. All other clues passed. Dots leave gradually at the edge but restart all at once, and playing a clip backwards turns that order round. The pilots wait until this is solved.

## New pilots

- New pilot patients: seeds 1000 to 1015, never used before.
- The rules for the pilots are in `config.py` and `src/pilot.py`, written before the pilots were run.
- Check E: the dots coherence at which the healthy side does as well on `lr` as on `flow` at 60%. If `flow` at 60% is above 97.5% correct, percent correct cannot match the tasks. Then the ratio of the two 75% thresholds is used, rounded to 5%.
- Number of patients: the smallest multiple of 10, and at least 30, that finds a true difference of 1.5 points in 80% of made-up studies.
- `src/pilot.py` uses only the spread of flow minus dots. It never computes or prints the average, so I do not know which training was ahead in the pilots.

## Choices the brief left open

- The label pairs are right / left, down / up, expanding / contracting, clockwise / anticlockwise.
- `damage` scores the healthy side with each damage map, because the readout there touches one column of the damaged half.
- The average gain at living and dead places uses the 9 x 9 cells that the readout sees, averaged over channels.
- The stages `far` (gate 5), `pilot` and `hardness` are extra. They never run on final patients.
- The conclusion says that a training beats its sham if the mean difference is above zero and Holm's p is below 0.05.
