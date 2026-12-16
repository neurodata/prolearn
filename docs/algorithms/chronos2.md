# Chronos-2

Chronos-2 is a forecaster pretrained on time series, from Amazon's `chronos-forecasting` with the `amazon/chronos-2` weights. It reads the labels $y_{1:t}$ through step $t$ as a series, with the inputs $x_{1:t+T_{\mathrm{h}}}$ through the horizon $T_{\mathrm{h}}$ as a covariate, one value per step. At each checkpoint it reads the whole history in context, and each future's inputs as known covariates. It trains on nothing.

(arch-chronos2)=
## Architecture

Chronos-2 itself perceives ($h$) both series, as patches, and thinks ($g$) in its 12 blocks, so $K = 12$. The patches' vectors are the internal representation, $z$. Decide ($f$) is its quantile head, whose median prolearn clips.

```{image} architectures/chronos2.svg
:alt: Chronos-2 reads the labels and the inputs, and prolearn clips its median
:class: schematic
```

*Chronos-2 forecasts the label series, with $x$ as a covariate known in the future. prolearn trains nothing. It clips the forecast's median to the interval from 0 to 1, as the probability of the second class, and thresholds it at one half. {class}`prolearn.baselines.Chronos2Classifier` wraps it.*

```{image} architectures/chronos2_model.svg
:alt: Chronos-2's architecture, with each series cut into patches that pass 12 shared blocks
:class: schematic
```

*The published model cuts each series into patches of 16 steps and turns each patch into a vector of width 768. In each of its 12 blocks, time attention runs along one series' patches, and group attention runs across the two series at one patch (Ansari et al. 2025, [arXiv 2510.15821](https://arxiv.org/abs/2510.15821)). Only the label series' outputs are read. Its sizes come from its [config](https://huggingface.co/amazon/chronos-2/blob/main/config.json), at revision 29ec376, and it has about 120 million weights. The figure leaves out the residual sums and norms inside a block, and the REG token between the past and future patches.*

Decide ($f$) reads one quantile. With $q_{0.5}(s, x_{1:t+T_{\mathrm{h}}}, y_{1:t}) \in \mathbb R$ the median Chronos-2 forecasts for step $s$, for $s = t + 1, \ldots, t + T_{\mathrm{h}}$:

$$
f(1 \mid q_{0.5}) = \min(1, \max(0, q_{0.5}(s, x_{1:t+T_{\mathrm{h}}}, y_{1:t})))
$$
