# Virtual patient: which motion training carries over after damage?

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JesisCoder/virtual-patient/blob/main/notebooks/demo.ipynb)

A stroke in the brain area V1 can leave a person blind in part of their view, and practice can bring back some motion vision there. **After the same damage and the same amount of practice, does optic flow training restore more of the *unpractised* motion tasks than left/right dot training?**

I tested this on 30 virtual patients: damaged copies of a neural network of motion vision. **This is a computer model. It contains no patient data and is not medical advice.**

![The four motion tasks: left or right, up or down, expanding or contracting, clockwise or anticlockwise](figures/four_tasks.gif)

*From left to right: left/right (practised by the dots copy), up/down (never practised), expanding/contracting (practised by the flow copy), rotation (never practised).*

![Scores on the two tasks that nobody practised, for 30 virtual patients](figures/figure2_main.png)

## The finding

**No, optic flow training did not restore more. In this model, left/right training came out slightly ahead, but the difference is too small to matter by the limit I fixed before the run.**

- **Both trainings carried over.** On the two unpractised tasks, the damaged side scored 69.8% without training, 78.6% after dots training and 77.7% after flow training, in this model. The healthy side is 21.5 points above no training.
- **The difference is small.** Flow minus dots is -0.85 points (95% interval -1.59 to -0.12, p = 0.035). Flow was ahead in 10 of 30 patients. My limit for "too small to matter" was 10% of the room for recovery, which is 2.15 points.
- **The average hides two opposite results.** Flow training was better on up/down by 1.49 points, and dots training was better on rotation by 3.18 points. I did not expect this pattern and I have not tested why it happens.
- **Only two of the five checks clearly support the small lead of dots.** The other three are unclear, and none contradicts it. With dots practised at a lower coherence (check E), the lead almost disappears.

| Settings | Flow minus dots | 95% interval | Main result |
| --- | --- | --- | --- |
| Main | -0.85 | -1.59 to -0.12 | |
| A: 30% spared | -0.17 | -0.56 to +0.19 | unclear |
| B: noise at 3 | -1.55 | -2.19 to -0.91 | supports |
| C: survivors in islands | -0.64 | -1.35 to +0.13 | unclear |
| D: 16 passes | -0.61 | -1.18 to -0.05 | supports |
| E: dots practised at 50% coherence | -0.05 | -0.67 to +0.53 | unclear |

"Supports" means the same direction, with a 95% interval that excludes zero. With more noise (check B), the interval reaches just past my limit, so the lead of dots could be larger there.

![Flow minus dots with the main settings and in the five checks](figures/figure5_checks.png)

<details>
<summary>All tasks, the secondary tests, damage and distance</summary>

Percent correct, averaged over 30 virtual patients and four coherences. 50 is guessing.

| Task | No training | Sham dots | Sham flow | Dots | Flow | Healthy side |
| --- | --- | --- | --- | --- | --- | --- |
| left/right | 64.8 | 65.9 | 64.8 | 81.4 | 76.5 | 91.5 |
| expanding/contracting | 61.6 | 61.9 | 62.0 | 72.8 | 76.0 | 88.3 |
| up/down | 71.2 | 71.6 | 71.3 | 78.2 | 79.7 | 90.9 |
| rotation | 68.3 | 68.4 | 68.6 | 79.0 | 75.8 | 91.6 |

| Secondary test | Difference | 95% interval | p after Holm |
| --- | --- | --- | --- |
| dots minus its sham, both unpractised tasks | +8.57 | +7.72 to +9.48 | < 0.001 |
| flow minus its sham, both unpractised tasks | +7.72 | +6.80 to +8.66 | < 0.001 |
| flow minus dots, up/down only | +1.49 | +0.58 to +2.38 | 0.005 |
| flow minus dots, rotation only | -3.18 | -4.15 to -2.25 | < 0.001 |

![Every task and every kind of training](figures/figure3_tasks.png)

Without any training of the gains, a new readout recovers more when more places survive:

![Damage and recovery](figures/figure1_damage.png)

When the test moved away from the trained place, flow training kept 84% of its gain at 1.1 degrees and 52% at 2.2 degrees, in this model. Dots training kept 97% and 90%. In one study, four patients kept 64.5% of the gain after flow training when the stimulus moved 1 to 2 degrees ([Awada 2022](https://pubmed.ncbi.nlm.nih.gov/35213337/)). Gains that are local cannot help far away, so the fall to zero is built into the model.

![Gain against distance](figures/figure4_spread.png)

</details>

## What was known and what is new

- **Known:** patients have regained some motion vision after practising simple moving dots ([Huxlin 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC2825043)) or optic flow ([Awada 2022](https://pubmed.ncbi.nlm.nih.gov/35213337/)).
- **New here:** both trainings are given to exactly the same damage, with sham training and unpractised tasks. I looked for a study that did this and found none. A person cannot be trained twice from the same starting point, but a model can.
- **Fixed in advance:** the tests, the limit and the conclusion rules are in [PLAN.md](PLAN.md), committed before any final patient was run.

## Limits

- It is a model. It can suggest experiments, not treatments.
- All virtual patients share one network. They differ in damage, noise and clips, so 30 of them are not like 30 people.
- **The two trainings differ in more than complexity.** Flow clips contain motion in every direction, while left/right clips contain two. The tasks are not equally hard either. This study cannot separate these reasons.
- **An earlier result pointed the other way.** In an earlier trial with separate reference code, seen before the final run (12 patients, another corrected version of the dots), flow was ahead by 3.7 points. So the direction may depend on details of the clips. PLAN.md did not mention this trial. [DEVIATIONS.md](DEVIATIONS.md) does.
- The first version of the moving dots had faults and was discarded before the final run. DEVIATIONS.md explains them.
- The match between network layers and brain areas is approximate. The model has no route around V1, no attention, no eye movement and no recovery over time.

## How to run it

**In the browser:** click the Colab badge, then **Runtime > Run all**. It damages and trains one virtual patient as a demonstration, and redraws the main figure from the saved results. No GPU is needed.

**On your computer** (tested with Python 3.15 on Windows, without a GPU):

```
git clone https://github.com/JesisCoder/virtual-patient
cd virtual-patient
pip install -r requirements.txt
git clone https://github.com/et22/stsbench external/stsbench
python -m pytest
python -m src.run --stage all --quick
python -m src.figures
```

`--quick` tries every stage on two patients with few clips, in a temporary folder. The full run order is in [docs/METHODS.md](docs/METHODS.md).

| File | What it holds |
| --- | --- |
| [PLAN.md](PLAN.md) | the question, the tests and the conclusion rules |
| [DEVIATIONS.md](DEVIATIONS.md) | every choice and change |
| [docs/METHODS.md](docs/METHODS.md) | the network, the clips and the statistics |
| [results/](results) | one line per patient, and `conclusion.json` |

## Licence and credits

This project's own code is under the [MIT licence](LICENSE). DorsalNet is by [Mineault et al. (2021)](https://papers.nips.cc/paper/2021/file/f1676935f9304b97d59b0738289d2e22-Paper.pdf), and its weights are loaded from [STSBench](https://github.com/et22/stsbench) (Trepka et al. 2025). Neither is copied here. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The other studies are listed in [PLAN.md](PLAN.md#references).
