# Online learning

An online learner updates on each step's new samples and never refits on the whole past. Online learners that read time leave chance on the switching task, as their batch counterparts do, except OGRU. On steep drift, only the online MLP with monomial features reaches the Bayes risk. [Settings](settings.md) defines both tasks.

```{include} figures/r5-online.inc
```

On the switching task, the online learners that read time start falling no later than their batch counterparts, and most descend more gradually. Pro-OForest is the slowest of them and ends well above the rest. The arms without time stay at chance in both modes, and so do the GRUs.

On steep drift, Pro-OMLP (monomial) falls to the Bayes risk within a few checkpoints and stays there, closer than its batch counterpart. OMLP levels off near the line of a boundary fitted midway, and Pro-OMLP (Fourier) sinks toward it by the end. The online forests stay at chance. The online Transformers fall from chance and wander between the midway line and chance, and OGRU stays just below chance, while the batch GRU reaches the Bayes risk.

## Use it

{doc}`../auto_examples/plot_online_learning` trains Pro-OMLP (monomial) and OMLP one step at a time on a short drifting stream.

## Reproduce

```{include} figures/online-learning-reproduce.inc
```
