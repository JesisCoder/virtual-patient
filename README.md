# Virtual patient: which motion training carries over after damage?

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JesisCoder/virtual-patient/blob/main/notebooks/demo.ipynb)

A stroke in the brain area V1 can leave a person blind in part of their view, and practice can bring back some motion vision there. Patient studies have trained people on simple moving dots or on optic flow. I found none that gave both kinds of training to the same damage. A model can.

**The question:** after the same damage and the same amount of practice, does optic flow training restore more of the *unpractised* motion tasks than left/right dot training?

> **Status: in progress.** The plan is fixed and the pilots are done. The results of the 30 final patients are not in this repository yet, so there is no answer to report. This is a model, not medical advice.

## The four motion tasks

| Left or right | Expanding or contracting | Up or down | Clockwise or anticlockwise |
| --- | --- | --- | --- |
| ![Dots moving left or right](figures/dots_lr_100.gif) | ![Dots expanding or contracting](figures/dots_flow_100.gif) | ![Dots moving up or down](figures/dots_ud_100.gif) | ![Dots rotating](figures/dots_rot_100.gif) |
| Practised by the dots copy | Practised by the flow copy | Never practised | Never practised |

The main score uses only the two tasks that are never practised.

## How it works

1. **Damage.** I take DorsalNet, a neural network of motion vision, and switch off most of the right half of its V1-like stage. 15% of places survive at random, and noise is added.
2. **Practice.** Copies of the same patient practise different tasks. Only small gains after the damage learn. The rest of the network stays frozen.
3. **Controls.** Sham copies see the same clips with shuffled answers. Another copy gets no training.
4. **Test.** Every copy is tested on all four tasks, on new clips.

## Checks passed before the final run

These come from five debug patients. They show that the model behaves sensibly. They do not answer the question.

| Check | Result |
| --- | --- |
| With no places spared, the score is a guess (50%) | 51.0% |
| More spared places give a better score (0, 5, 15, 30, 50% spared) | 51.0, 52.6, 62.4, 76.2, 84.9% |
| Dots practice beats its sham on left/right | 80.2% against 63.1% |
| Flow practice beats its sham on expanding/contracting | 73.0% against 57.8% |
| The healthy side scores above 80% on every task | at least 88.6% |

## Limits

- All virtual patients share one network, so 30 of them are not like 30 people.
- The match between network layers and brain areas is approximate.
- The model has no route around V1, no attention, no eye movement and no recovery over time.
- Flow clips contain motion in every direction, while left/right clips contain two. If flow wins, this variety may be the reason.

An earlier trial with separate code was seen before the final run. It is disclosed in [DEVIATIONS.md](DEVIATIONS.md).

## Try it

- **In the browser:** click the Colab badge, then **Runtime > Run all**. It damages and trains one debug patient, and needs no GPU. The last cell needs the final results, so it stops with an error for now.
- **On your computer:**

```
git clone https://github.com/JesisCoder/virtual-patient
cd virtual-patient
pip install -r requirements.txt
git clone https://github.com/et22/stsbench external/stsbench
python -m pytest
```

## Read more

- [PLAN.md](PLAN.md): the question, tests and conclusion rules, fixed before any final patient was run
- [DEVIATIONS.md](DEVIATIONS.md): every choice and change, including two faults I found in the first moving dots
- [docs/METHODS.md](docs/METHODS.md): the network, the clips, the statistics and the run order

## Licence and credits

My own code is under the [MIT licence](LICENSE). DorsalNet is by [Mineault et al. (2021)](https://papers.nips.cc/paper/2021/file/f1676935f9304b97d59b0738289d2e22-Paper.pdf), and its weights are loaded from [STSBench](https://github.com/et22/stsbench) (Trepka et al. 2025). Neither is copied here. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The patient studies are listed in [PLAN.md](PLAN.md#references).
