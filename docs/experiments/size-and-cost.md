# Size and cost

Reaching low prospective risk does not take a large model or much computation. On each setting, learners with a few thousand parameters reach risk as low as learners with a hundred thousand, and the small ones spend far fewer training FLOPs to get there. [Settings](settings.md) defines the settings.

Each dot is one seed. Its late risk is the mean over the last quarter of its checkpoints, as in the pages' rule for leaving chance. Filled dots are batch arms and hollow dots online arms, as batch curves are solid and online curves dashed. The networks count their parameters from each run's architecture. The forests count the split features, thresholds and leaf values their prediction reads, as their runs record them, and take star markers. Some forest runs, every one on `periodic-single` among them, recorded no count, so they are missing from Figure 2.

```{include} figures/r6-flops.inc
```

On the switching task, Pro-MLP, Pro-OMLP and Pro-Forest reach low risk at the cheap end of the axis. The Transformers that reach it sit far to their right, and DeepAR further still. Pro-TF (Fourier, small) has about as many parameters as Pro-MLP, and sits between Pro-MLP and the full-size Transformers. Size alone does not explain the gap in cost. On steep drift, Pro-OMLP (monomial) reaches the Bayes risk with the fewest training FLOPs of any arm.

```{include} figures/r6-weights.inc
```

On every setting, an MLP with a few thousand parameters reaches risk as low as the Transformers with a hundred thousand. Pro-TF (Fourier, small) matches Pro-MLP's parameter count and reaches low risk on the switching task.

## Use it

{doc}`../auto_examples/plot_size_and_cost` meters the training FLOPs of Pro-MLP on a short switching stream and reads its parameter count.

## Reproduce

```{include} figures/size-and-cost-reproduce.inc
```
