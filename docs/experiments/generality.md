# Generality

The table says, for each learner, where it beats what a learner without time can reach. On the switching tasks that bar is chance, since each input is labeled both ways in equal measure. On drift it is the risk of a boundary fitted midway, since a learner without time can track where the classes are but not where they will be. [Settings](settings.md) defines both.

The test is the pages' rule with the bar in place of chance. Each seed gives its mean risk over the last quarter of its checkpoints. The mean over seeds must be at least 0.05 below the bar, and a one-sided $t$-test over seeds must put it below the bar at level 0.05. Beating the bar is not reaching the Bayes risk. The result pages show how far each learner falls.

🟢 marks a learner that beats the bar, and 🔴 one that does not. A learner that ran with several time encodings beats it in a setting when any of its encodings does, and the cell names those that do. ⚫ marks a forecaster on a setting with more than one sample per step, where it cannot run. ⚪ marks a learner with no shown run in that setting yet.

```{include} figures/generality.inc
```

No time encoding beats the bar on both kinds of task for the MLP, the forests or the Transformer. Fourier features carry the switching tasks, and only monomials carry the drift, for the batch and the online MLP. The Transformers do not beat the midway boundary on drift over the last quarter of the run, with monomial features or rotary steps, since their risk swings between checkpoints ([Prospective context learning](context-learning.md)). The trees read only Fourier features here and fail on drift. The GRU beats the bar only on drift, where its query offsets count the steps ahead. DeepAR beats chance on the switching task, late, and Chronos-2 does not.
