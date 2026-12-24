# Third-party notices

The MIT licence in [LICENSE](LICENSE) covers only this project's own code. The work below belongs to other people and keeps its own terms. None of their files, and not the network's weights, are copied into this repository. They are downloaded separately into `external/`.

| Work | Source | Terms | Where it is used here |
| --- | --- | --- | --- |
| STSBench | https://github.com/et22/stsbench | MIT | Its copy of DorsalNet and the weights are loaded by `load_net` in `src/model.py`, the tests and `notebooks/demo.ipynb` |
| DorsalNet | https://github.com/patrickmineault/your-head-is-there-to-move-you-around | MIT | `load_net`, `s1_response` and `features` in `src/model.py`. `s1_response` repeats the steps of DorsalNet's first stage in a faster form, and `features` runs its later blocks |
| SlowFast | https://github.com/facebookresearch/SlowFast | Apache License 2.0, http://www.apache.org/licenses/LICENSE-2.0 | DorsalNet's `resblocks.py` is adapted from it. `src/model.py` runs those blocks |

## STSBench's licence (MIT)

```
Copyright (c) 2025 Ethan Trepka

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## DorsalNet's licence

```
MIT License

Copyright (c) 2020 Patrick Mineault

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```
