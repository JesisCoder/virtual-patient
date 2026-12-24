# Methods

All settings are in `config.py`. The rules for the statistics are in [PLAN.md](../PLAN.md). Every choice and change is in [DEVIATIONS.md](../DEVIATIONS.md).

## The network

DorsalNet (Mineault et al. 2021) is a small network for motion. It has 55,296 numbers, all frozen here. A clip goes through these steps:

| Step | Shape for n clips | File |
| --- | --- | --- |
| Clip | n x 8 frames x 112 x 112 pixels | `src/stimuli.py` |
| `s1`, the V1-like stage | n x 64 channels x 8 frames x 28 x 28 places | `src/model.py` |
| Damage: dead places are set to 0 | same | `src/model.py` |
| Noise: a new random number for every value | same | `src/model.py` |
| Gains: one multiplier per channel and place | same | `src/train.py` |
| `res0`, `res1`, `res2` | n x 32 channels x 8 x 28 x 28 | DorsalNet |
| Average over frames, then 9 x 9 places around the dots into 3 x 3 | n x 288 | `src/model.py` |
| Readout: logistic regression | n answers | `src/evaluate.py` |

Only the places that can affect the answer are computed. The tests check that this gives the same numbers as the whole map.

## The dots

- 40 dots per clip, each a whole 2 x 2 square, +1 or -1 on a background of 0. They move 2 pixels per frame inside a circle of radius 18 pixels.
- Coherence is the chance that a dot follows the label. The others keep one random direction.
- `lr` and `ud` dots move in straight lines. A dot that leaves comes back at the other end of its own line.
- `flow` dots move away from the centre. A dot that leaves restarts at a random place.
- `rot` dots move along circles. Within 1.3 pixels of the centre, they turn at most 90 degrees per frame.
- Dots move for 400 steps before the first recorded frame.
- A label 1 clip is a label 0 clip played backwards.

`src/clues.py` tests whether the label can be guessed without motion.

## One patient

One seed gives one damage map, one noise seed and one set of clips. All copies share them. The noise is 2 times the standard deviation of `s1` on 50 clean clips at the healthy place.

## Practice

The gains start at 1. They learn together with a temporary readout from 300 clips at 60% coherence, 8 times through, in groups of 30, with Adam. Every pass gets new noise. Then the gains are frozen and the temporary readout is thrown away. Sham copies see the same clips with shuffled answers.

## Tests

For every test, a new readout is fitted on 200 clips at 60% coherence. It then answers 400 new clips, 100 each at 15, 30, 60 and 100%. The score is the average percent correct. In the `damage` experiment, "before" uses the readout of the healthy side at the damaged place, and "after" fits a new one there.

## Statistics

The unit is the patient. `src/stats.py` holds a paired sign-flip test with 100,000 flips, bootstrap intervals with 10,000 resamples and Holm's correction. `src/conclude.py` applies the rules of the plan.

## Run order

```
python -m src.clues
python -m src.run --stage hardness --patients 1100-1115 --out results/pilot
python -m src.run --stage pilot --patients 1100-1115 --out results/pilot
python -m src.pilot
python -m src.run --stage all --patients 100-104 --out results/debug
python -m src.run --stage far --patients 100-104 --out results/debug
python -m src.gates
python -m src.run --stage all --patients FIRST-LAST
python -m src.conclude
python -m src.figures
python -m src.tables
```

`FIRST-LAST` are the final patients in PLAN.md. A run that stops can be started again with the same command.
