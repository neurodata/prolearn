# Settings

A result rests on two things: the data a learner sees, and the eval that scores it.

The data are synthetic: six simulated streams test the claims of the result pages, and no result page runs a seventh, block parity. Two switch between two tasks, and two drift without repeating. Each pair has one sample per step in one setting, so the forecasters can read it as a series, and more in the other. The fifth switches and drifts at once. The sixth switches among tasks by a hierarchical Markov process. Each run lasts 500 steps and is scored every 50 steps from step 0.

```{toctree}
:maxdepth: 1
:caption: Synthetic data

switching
steep-drift
periodic-drift
hierarchical-markov
block-parity
```

```{toctree}
:maxdepth: 1
:caption: Scoring

evals
reading-figures
```
