# Size and cost

Reaching low prospective risk does not take a large model or much computation. On each setting, learners with a few thousand learned numbers reach risk as low as learners with a hundred thousand, and the small ones spend far fewer training FLOPs to get there. [Settings](settings.md) defines the settings.

Each dot is one seed. Its late risk is the mean over the last quarter of its checkpoints, as in the pages' rule for leaving chance. Filled dots are batch arms and hollow dots online arms, as batch curves are solid and online curves dashed. The networks count their weights, computed from each run's architecture. The forests count the numbers their prediction reads, their split features, thresholds and leaf values, as their runs record them, and take star markers. That count is not a weight count, so a star sits on the same axis as a dot but measures something else. Some forest runs, every one on `periodic-single` among them, recorded no count, so they are missing from Figures 2 and 3. DeepAR records no weight count either.

```{include} figures/r6-flops.inc
```

On the switching tasks, Pro-MLP and Pro-OMLP reach low risk at the cheap end of the axis, and Pro-Forest joins them with Poisson samples. The Transformers that reach it sit far to their right, and DeepAR further still on the task it runs. On steep drift, Pro-OMLP (monomial) reaches the Bayes risk with the fewest training FLOPs of any arm.

```{include} figures/r6-weights.inc
```

On every setting, an MLP with a few thousand weights reaches risk as low as the Transformers with a hundred thousand. Pro-TF (Fourier, small) matches Pro-MLP's weights and reaches low risk on the switching task.

```{include} figures/r6-reach.inc
```

Matching Pro-MLP's weights moves the Transformer's cost well to the left, but not to Pro-MLP's, so weight count alone does not explain the gap in cost.

## Use it

{doc}`../auto_examples/plot_size_and_cost` meters the training FLOPs of Pro-MLP on a short switching stream and reads its weight count.

## Reproduce

```{include} figures/size-and-cost-reproduce.inc
```
