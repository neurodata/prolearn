# Generality

The table says, for each learner, where it leaves chance. It is drawn from the committed runs, by the rule of [Settings](settings.md): mean late risk over seeds at least 0.05 below chance, with a one-sided $t$-test at level 0.05. Leaving chance is not reaching the Bayes risk: a learner that tracks the drift near a boundary fitted midway leaves chance too. The result pages show how far each one falls.

🟢 marks a learner that leaves chance, 🔴 one that stays at chance. A learner that ran with several time encodings leaves chance in a setting when any of its encodings does, and the cell names those that do. ⚫ marks a forecaster on a setting with more than one sample per step, where it cannot run. ⚪ marks a learner with no shown run in that setting yet.

```{include} figures/generality.inc
```

No time encoding leaves chance on both kinds of task for the MLP, the forests or the Transformer: Fourier features carry the switching tasks and polynomial features the drift. Rotary steps leave chance on both, though on drift RoPE-TF swings between the Bayes risk and chance ([Prospective context learning](context-learning.md)). The trees, which read only Fourier features here, do not leave chance on drift. The GRU leaves chance only on drift, where its query offsets count the steps ahead. DeepAR leaves chance on the switching task, late, and Chronos-2 does not.
