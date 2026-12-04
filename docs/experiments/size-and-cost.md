# Size and cost

Reaching low prospective risk does not take a large model or much computation. On the switching task with one sample per step, where every family runs, learners with a few thousand parameters reach risk as low as learners with a hundred thousand. The small ones spend far fewer training FLOPs to get there. Each family appears in batch, with Fourier features where it reads time. [Settings](settings.md) defines the task.

Each dot is one seed. Its late risk is the mean over the last quarter of its checkpoints, as in the pages' rule for leaving chance. The networks count their parameters from each run's architecture. The forest counts the split features, thresholds and leaf values its prediction reads, as its runs record them, and takes star markers. Some of its runs recorded no count, so they are missing from Figure 2 until they rerun (#275).

```{include} figures/r6-flops.inc
```

Pro-MLP and Pro-Forest reach low risk at the cheap end of the axis. The Transformers that reach it sit far to their right, and DeepAR further still. Pro-TF (small) has about as many parameters as Pro-MLP, and sits between Pro-MLP and the full-size Transformer. Size alone does not explain the gap in cost. The GRU stays at chance.

```{include} figures/r6-weights.inc
```

An MLP with a few thousand parameters reaches risk as low as a Transformer with a hundred thousand. Pro-TF (small) matches Pro-MLP's parameter count and reaches low risk too.

## Use it

{doc}`../auto_examples/plot_size_and_cost` meters the training FLOPs of Pro-MLP on a short switching stream and reads its parameter count.

## Reproduce

```{include} figures/size-and-cost-reproduce.inc
```
