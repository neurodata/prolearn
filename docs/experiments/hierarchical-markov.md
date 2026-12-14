# Time features learn a hierarchical Markov process

On Scenario 3 of De Silva et al. (2024), Pro-MLP keeps falling toward the Bayes risk of 0, while MLP stops at 0.25, the best risk a rule can reach without the step. [Hierarchical Markov](../settings/hierarchical-markov.md) defines the process.

```{include} figures/r8-hierarchical.inc
```

**Why 0.25.** Task 1 holds the second half of every block, so it covers half the steps of any 200-step horizon. Tasks 0 and 2 share the other half, with fractions $a$ and $b$, where $a + b = 1/2$. A task labels two adjacent quadrants, and the tasks are one quadrant apart. So only the two middle quadrants hold both labels:

- in the quadrant that task 0 labels 1 and task 1 labels 0, the smaller label has mass $\min(a/2, 1/4) = a/2$,
- in the quadrant that task 1 labels 1 and task 2 labels 0, it has mass $\min(1/4, b/2) = b/2$.

A rule that reads the quadrant but not the step errs on at least $a/2 + b/2 = 1/4$ of the samples, for any jump rate. A simulation of 200,000 steps gives 0.2498.

**Limit.** At step 500 Pro-MLP is at 0.065 and still falling. These runs stop there, so they do not show how close to 0 it gets.

**Reproduce.**

```{include} figures/hierarchical-markov-reproduce.inc
```
