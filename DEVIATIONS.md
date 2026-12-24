# Choices and deviations

## Open problem: the `flow` task has a cue that is not motion

Black and white dots cancel out, so the average brightness of both labels is equal. The number of lit pixels is not. At 100% coherence, contracting clips have about 1.3 times as many lit pixels as expanding clips, because contracting dots gather inside the circle and expanding dots leave it. The other three tasks do not have this difference. `tests/test_stimuli.py` keeps this as a known failing check.

## Open problem: many dots move against their label

A dot that leaves the square comes back on the opposite side and keeps its old direction. In an expanding clip it then moves towards the centre. At 100% coherence, only 10% of the visible dots in `flow` and 49% in `rot` still move the labelled way in the last frame. In `lr` and `ud` all of them do. `test_directions` does not show this, because it skips dots that wrap around.

## Choices the brief left open

- The label pairs are right / left, down / up, expanding / contracting, clockwise / anticlockwise.
- In `rot`, each dot moves in a straight line along the tangent at its starting point, as in the reference code.
- `damage` scores the healthy side with each damage map, because the readout there touches one column of the damaged half.
- The average gain at living and dead places uses the 9 x 9 cells that the readout sees, averaged over channels.
- The extra stage `far` exists only for gate 5.
