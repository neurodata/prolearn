# Chronos-2

Chronos-2 is a forecaster pretrained on time series, from Amazon's `chronos-forecasting` with the `amazon/chronos-2` weights. It reads the labels $y_{1:t}$ through step $t$ as a series, with the inputs $x_{1:t+T_{\mathrm{h}}}$ through the horizon $T_{\mathrm{h}}$ as a covariate, one value per step. At each checkpoint it reads the whole history in context, and each future's inputs as known covariates. It trains on nothing.

(arch-chronos2)=
## Architecture

Chronos-2 takes the same three steps as {doc}`the other agents <index>`:

- **perceive ($h$)** cuts each series into patches of 16 steps, and turns each patch into a vector, $z$
- **think ($g$)** lets the patches read each other, in 12 blocks
- **decide ($f$)** turns the label series' vectors into forecasts, and prolearn reads the median

```{image} architectures/chronos2.svg
:alt: Chronos-2 reads the labels and the inputs, and prolearn clips its median
:class: schematic
```

*Chronos-2 forecasts the label series, with $x$ as a covariate known in the future. prolearn trains nothing. It clips the forecast's median to the interval from 0 to 1, as the probability of the second class, and thresholds it at one half. {class}`prolearn.baselines.Chronos2Classifier` wraps it.*

(chronos2-inside)=
## Inside Chronos-2

```{image} architectures/chronos2_model.svg
:alt: Chronos-2's architecture, with each series cut into patches that pass 12 shared blocks
:class: schematic
```

*The published model (Ansari et al. 2025, [arXiv 2510.15821](https://arxiv.org/abs/2510.15821)), for patch $r$ of each series. Both series use the same weights. Its sizes come from its [config](https://huggingface.co/amazon/chronos-2/blob/main/config.json), at revision 29ec376, and it has about 120 million weights.*

Series $i = 1$ is the labels and $i = 2$ is the input (with more inputs, each is one more series). $N_{\mathrm{p}}$ is the number of patches per series, past and future.

**Perceive ($h$).** The three lower boxes turn 16 steps of a series into one vector:

> **for** each series $i$ and each patch $r = 1, \ldots, N_{\mathrm{p}}$ **do**
>
> 1. **scale:** $\tilde x_{s} \gets \mathrm{arcsinh}((x_{s} - \mu_{i}) / \sigma_{i})$ for each step $s$ of the patch `# mean and standard deviation of series i through step t`
> 2. **join:** $u_{i,r} \gets (\mathrm{time}, \tilde x, \mathrm{known}) \in \mathbb R^{48}$ `# 3 numbers for each of the 16 steps`
> 3. **project:** $z_{i,r} \gets W_{2} \, \mathrm{ReLU}(W_{1} u_{i,r}) + W_{3} u_{i,r}$ `# 3,072 hidden units, then 768 numbers`
>
> **end for**

The arcsinh is close to a straight line near 0 and to a logarithm far from it, so it shrinks outliers. *Known* is 1 for a value the model may read and 0 for one it may not. The future labels are unknown, so their patches hold only the time. Those empty patches become the forecast.

**Think ($g$).** Each block has three parts, and each adds its result to the patch's vector. The two attentions differ in which patches they read, and only time attention is told how far apart they are:

```{image} architectures/chronos2_attention.svg
:alt: Time attention reads every patch of the same series, and group attention reads the same patch of every series
:class: schematic
```

*What one patch reads, for a future patch of the labels. Columns are patches in time order, and a question mark is an empty patch.*

> **repeat** 12 times `# 12 blocks, each with its own weights`
>
> 1. **time attention: for** each series $i$ and patch $r$ **do**
>     - **for** $r' = 1, \ldots, N_{\mathrm{p}}$ **do** $\tilde \alpha_{r'} \gets \exp(q_{i,r}^{\top} k_{i,r'})$ **end for** `# every patch of series i, past and future`
>     - $z_{i,r}^{\prime} \gets z_{i,r} + W_{O} \sum_{r'} \tilde \alpha_{r'} v_{i,r'} \, / \, \sum_{r'} \tilde \alpha_{r'}$
>
>     **end for**
> 2. **group attention: for** each series $i$ and patch $r$ **do**
>     - **for** each series $i'$ **do** $\tilde \alpha_{i'} \gets \exp(q_{i,r}^{\top} k_{i',r})$ **end for** `# patch r of every series`
>     - $z_{i,r}^{\prime\prime} \gets z_{i,r}^{\prime} + W_{O} \sum_{i'} \tilde \alpha_{i'} v_{i',r} \, / \, \sum_{i'} \tilde \alpha_{i'}$
>
>     **end for**
> 3. **feedforward:** $z_{i,r} \gets z_{i,r}^{\prime\prime} + W_{2} \, \mathrm{ReLU}(W_{1} \, \mathrm{RMSNorm}(z_{i,r}^{\prime\prime}))$ for each $i$ and $r$ `# one patch at a time`
>
> **end repeat**

As in {ref}`the Transformer <attention-block>`, each patch makes a query $q$, a key $k$ and a value $v$ from the RMSNorm of its vector. Each part of each block has its own weights. Time attention carries information along a series. Its queries and keys are rotated by $r$, so it can tell how far apart two patches are. Group attention has no rotation, since series have no order. Group attention is how the labels learn from the input: it is the only place the two series meet.

**Cost.** Time attention makes $N_{\mathrm{p}}^{2}$ comparisons per series in each block, so it is quadratic in the length of the series. Patches of 16 steps make that 256 times fewer than one token per step would. Group attention makes one comparison per series for each patch, here 2.

**Decide ($f$).** The quantile head reads only the labels' future patches. From each, it makes 21 quantiles for each of 16 steps, and undoes the scaling:

$$
q_{\tau} = \mu_{1} + \sigma_{1} \sinh(V_{2} \, \mathrm{ReLU}(V_{1} z_{1,r}) + V_{3} z_{1,r})
$$

Here $\tau$ runs over 21 levels from 0.01 to 0.99, and the weights $V$ are the head's own.

The steps show one attention head. Each of the 12 heads has its own $q$, $k$, $v$ and $W_{O}$, and their results are summed, which equals joining them and applying one larger matrix. They leave out constant terms, a last RMSNorm before the head, and one extra learned vector, called REG, between the past and future patches. They follow the model's [code](https://github.com/amazon-science/chronos-forecasting/tree/main/src/chronos/chronos2).

## What prolearn reads

prolearn reads one quantile. With $q_{0.5}(s, x_{1:t+T_{\mathrm{h}}}, y_{1:t}) \in \mathbb R$ the median Chronos-2 forecasts for step $s$, for $s = t + 1, \ldots, t + T_{\mathrm{h}}$:

$$
f(1 \mid q_{0.5}) = \min(1, \max(0, q_{0.5}(s, x_{1:t+T_{\mathrm{h}}}, y_{1:t})))
$$
