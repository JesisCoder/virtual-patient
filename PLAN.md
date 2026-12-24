# Plan

I fixed this plan before running any final patient. Changes after this point go in [DEVIATIONS.md](DEVIATIONS.md).

## The question

After the same damage and the same amount of practice, does optic flow training restore more of the *unpractised* motion tasks than left/right dot training?

A stroke in V1 can leave a person blind in part of their view, and practice can bring back some motion vision there. Patient studies trained people on simple moving dots (Huxlin 2009) or on optic flow (Awada 2022). I found none that gave both kinds of training to the same damage. A model can.

## The virtual patient

I use DorsalNet, a neural network of motion vision. I switch off most of its V1-like stage (`s1`) on one side and add noise. Small adjustable gains sit after the damage. They learn while the rest of the network stays frozen. One patient is one damage map, one noise seed and one set of clips. All copies of a patient share them.

| Task | Decision | Kind | Practised? |
| --- | --- | --- | --- |
| `lr` | right or left | simple | by the dots copy |
| `flow` | expanding or contracting | complex | by the flow copy |
| `ud` | down or up | simple | never |
| `rot` | clockwise or anticlockwise | complex | never |

The main score uses only `ud` and `rot`.

| Copy | Practice | Gains |
| --- | --- | --- |
| `none` | none | all 1 |
| `sham_dots`, `sham_flow` | the same clips with shuffled answers | one per channel per place |
| `dots` | `lr` | one per channel per place |
| `flow` | `flow` | one per channel per place |
| `dots_shared`, `flow_shared` | as above | one per channel, used at every place |

## Settings

| Setting | Value |
| --- | --- |
| Clip | 8 frames, 112 x 112 pixels, background 0 |
| Dots | 40 per clip, 2 x 2 pixels, each +1 or -1, 2 pixels per frame, inside a circle of radius 18 |
| Settling | 400 steps before the first recorded frame. Label 1 is a label 0 clip played backwards |
| Places (x, y) | healthy (30, 24), trained (82, 24) |
| Damage | right half of the 28 x 28 `s1` map, 15% of places spared at random |
| Noise | 2 x the standard deviation of `s1` on 50 clean healthy clips, added after the damage |
| Training | 300 clips at 60% coherence, 8 passes, batches of 30, Adam, rate 0.03 for gains and 0.01 for the temporary readout |
| Test | new readout fitted on 200 clips at 60%, then 400 clips, 100 each at 15, 30, 60 and 100% coherence |
| Score | percent correct, averaged over the four coherences |
| Debug patients | seeds 100 to 104 |
| Pilot patients | seeds 1100 to 1115 |
| **Final patients** | **seeds 200 to 229 (30 patients)** |

The radius of 18 pixels stands for the 5 degree radius used by Awada 2022, so 1 degree is 3.6 pixels. This is a rough match, not a measurement.

## Gates before the final run

On the debug patients:

1. With 0% spared, the "after" score is between 45 and 55 on average.
2. In `damage`, the "after" score rises as more places are spared.
3. At the trained place, `dots` beats `sham_dots` on `lr`, and `flow` beats `sham_flow` on `flow`, on average.
4. `none` on the healthy side is above 80 on every task.
5. With local gains, the score at the place `far` (82, 88) is exactly the same as for `none`.

All five passed. The "after" scores were 51.0, 52.6, 62.4, 76.2, 84.9 for 0, 5, 15, 30 and 50% spared. On `lr`, `dots` scored 80.2 and `sham_dots` 63.1. On `flow`, `flow` scored 73.0 and `sham_flow` 57.8. The healthy side scored at least 88.6 on every task.

## Main test

For each final patient: (average score of `flow` on `ud` and `rot`) minus (average score of `dots` on `ud` and `rot`), at the trained place, with local gains. I use a two-sided paired sign-flip test with 100,000 random flips and the threshold p < 0.05. I report the mean difference with a 95% bootstrap interval from 10,000 resamples. The unit is the patient, never the clip.

**Number of patients.** In the pilots, flow minus dots had a standard deviation of 1.81 points between patients. The rule, written before the pilots: the smallest multiple of 10, and at least 30, that finds a true difference of 1.5 points in at least 80% of made-up studies. This gives **30 patients**. They find 1.5 points 99% of the time and 2.5 points in practically every study. That is the number I had before, so it did not change.

**The limit for "practically equal".** 10% of the room for recovery, which is the healthy score minus the `none` score, averaged over `ud` and `rot` and over the final patients. If the whole 90% bootstrap interval of the main difference lies inside plus or minus this limit, the two are practically equal.

## Secondary tests

The same sign-flip test, with Holm's correction across these four:

1. `dots` minus `sham_dots`, on `ud` and `rot`.
2. `flow` minus `sham_flow`, on `ud` and `rot`.
3. `flow` minus `dots`, on `ud` only.
4. `flow` minus `dots`, on `rot` only.

## Checks on the main result

Each repeats the main comparison with one thing changed, on the same patients. None can replace the main test.

| Check | Change | Worry it answers |
| --- | --- | --- |
| A | 30% spared | The answer may hold for only one amount of damage |
| B | noise at 3 instead of 2 | The answer may depend on the noise |
| C | survivors in islands (`patchy`) | Real damage is not scattered evenly |
| D | 16 passes instead of 8 | One kind of training may simply need more practice |
| E | dots practised at 50% coherence, flow still at 60% | The two practised tasks are not equally hard |

For check E, the healthy side of the pilots scored 98.69% on `flow` at 60% coherence. That is too close to 100 to match the tasks by percent correct. By my rule, I used the coherence that gives 75% correct instead. It is lower for `lr` than for `flow`, and the same ratio turns 60% into 50%.

A check **supports** the main result if its mean difference has the same sign and its 95% interval excludes zero. It **contradicts** it if the sign is opposite and the 95% interval excludes zero.

## Conclusion rules

I use the first row that fits.

| Row | Result | Conclusion |
| --- | --- | --- |
| 1 | Main p < 0.05, and the 90% interval is inside the limit | "In this model there is a consistent difference, but it is too small to matter by my limit." |
| 2 | Main p < 0.05, and any check contradicts it | "In this model the answer depends on the settings." I name them. |
| 3 | Main p < 0.05, and at least four of the five checks support it | "In this model, [flow or dots] training carries over better to unpractised motion tasks." |
| 4 | Main p < 0.05 otherwise | "Found with the main settings, but not confirmed by enough checks." |
| 5 | 90% interval inside the limit | "In this model the two trainings are practically equal for unpractised tasks." I list any check whose 95% interval excludes zero. |
| 6 | None of these | "The data do not settle the question." |

If neither training beats its sham in secondary tests 1 and 2, I add: "Neither training was shown to carry over, so the comparison says little." Beating means a mean above zero and Holm's p below 0.05.

`src/conclude.py` applies these rules. It was written and tested on made-up results before the final run.

## Spread is descriptive

The gain at a distance is the trained copy's score minus the `none` score at that same distance. The share of the gain left is the average gain at a distance divided by the average gain at the trained place, with bootstrap intervals over patients. The circles of dots overlap up to 10 degrees apart, so some spread is expected. With local gains, no change far away is **built into the model** and is not a discovery. What can be learned is how each curve compares with the patient studies.

## What was known before the plan

- **The first dots were faulty.** Contracting clips had 1.3 times as many lit pixels as expanding clips, so `flow` could be answered without seeing motion. Many dots also moved against their label after re-entering the circle. I replaced the dots for all four tasks. DEVIATIONS.md gives the details, including a second fault in my first fix.
- **The old pilots are discarded.** They used the faulty dots (seeds 900 to 917 and a few earlier ones). In 16 of them, dots led flow on the unpractised tasks by 3.0 points. I knew this when I wrote the plan, but it says little about the new dots.
- **The new dots pass every test for clues other than motion** at every coherence, on clips not used to fit the tests. The numbers are in `results/clues.json`.
- **New pilots, seeds 1100 to 1115,** gave the number of patients and the coherence in check E. I used only the spread of flow minus dots. I did not compute the average, so I do not know which training was ahead.
- The debug patients showed that both trainings improve the task they practise. Flow minus dots was not computed for them.
- The other settings and the limit come from the time of the old pilots.

## What this study cannot show

- It is a model. It can suggest experiments, not treatments. It is not medical advice.
- All patients share one network. They differ in damage, noise and clips, not in brain wiring, so 30 virtual patients are not like 30 people.
- The match between network layers and brain areas is approximate.
- There is no route around V1, no attention, no eye movement and no recovery over time.
- The brain does not learn by this kind of step-by-step error correction, as far as is known.
- Dead places are fully silent, apart from added noise. Real damaged tissue may behave differently.

## References

- Huxlin et al. 2009, https://pmc.ncbi.nlm.nih.gov/articles/PMC2825043. Trained five patients on moving dots. The gain was lost more than 2 to 4 degrees away.
- Das et al. 2014, https://pmc.ncbi.nlm.nih.gov/articles/PMC4145170
- Cavanaugh et al. 2015, https://pmc.ncbi.nlm.nih.gov/articles/PMC4585331. High internal noise in the blind field, the reason for adding noise.
- Barbot et al. 2021, https://pmc.ncbi.nlm.nih.gov/articles/PMC8528839. Spared V1 activity predicts recovery.
- Awada et al. 2022, https://pubmed.ncbi.nlm.nih.gov/35213337/. Optic flow training. Four patients kept 64.5% of the gain when the stimulus moved 1 to 2 degrees.
- Moore et al. 2023, https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2023.1274824/full. Random damage in an image network.
- Mineault et al. 2021, DorsalNet, https://papers.nips.cc/paper/2021/file/f1676935f9304b97d59b0738289d2e22-Paper.pdf
- Clifford et al. 1999, https://www.bu.edu/bravi/files/2018/11/clifford1999complex_motion_speed.pdf. Moving dots with wrap-around that keeps the density even.
- Trepka et al. 2025, STSBench, https://github.com/et22/stsbench
