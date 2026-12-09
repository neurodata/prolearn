# Online learning

An online learner updates on each step's new samples and never refits on the whole past. Online, each family does what it does in batch, except the GRU on drift. Each row draws one family, batch solid and online dashed, with Fourier features on switching and monomials on drift. [Settings](settings.md) defines both tasks.

## Online MLPs and Transformers come near the Bayes risk on both tasks

```{include} figures/r5-online.inc
```

On the switching task, the online MLP and Transformer start falling no later than their batch counterparts, and descend more gradually. The online forest leaves chance too, but slowly, and ends well above the batch forest. Both GRUs stay at chance.

On steep drift, Pro-OMLP (monomial) falls to the Bayes risk within a few checkpoints and stays there, closer than its batch counterpart. Pro-OTF (monomial) falls below the midway line and wanders near the Bayes risk, as Pro-TF (monomial) does. The forests stay at chance in both modes. The batch GRU reaches the Bayes risk within two checkpoints, and OGRU levels off just below chance.

**Use it.** {doc}`../auto_examples/plot_online_learning` trains Pro-OMLP (monomial) and OMLP one step at a time on a short drifting stream.

**Reproduce.**

```{include} figures/online-learning-reproduce.inc
```
