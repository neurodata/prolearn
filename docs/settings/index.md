# Settings

A result rests on two things: the experiments that generate the data, and the eval that scores each learner on them.

Five simulated streams test the claims of the result pages, and a sixth tunes the learners. Two switch between two tasks, and two drift without repeating. Each pair has one sample per step in one setting, so the forecasters can read it as a series, and more in the other. The fifth switches and drifts at once. Each run lasts $T = 500$ steps and is scored every 50 steps from step 0.

```{toctree}
:maxdepth: 1
:caption: Synthetic experiments

switching
steep-drift
periodic-drift
xor-trunk
block-parity
```

```{toctree}
:maxdepth: 1
:caption: Scoring

evals
reading-figures
```
