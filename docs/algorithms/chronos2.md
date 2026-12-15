# Chronos-2

Chronos-2 is a forecaster pretrained on time series, from Amazon's `chronos-forecasting` with the `amazon/chronos-2` weights. It reads the labels $y_{1:t}$ through step $t$ as a series, with the inputs $x_{1:t+H}$ through the horizon $H$ as a covariate, one value per step. At each checkpoint it reads the whole history in context, and each future's inputs as known covariates. It trains on nothing.

(arch-chronos2)=
## Architecture: decide ($f$)

```{image} architectures/chronos2.svg
:alt: Chronos-2, a pretrained encoder over patches of the label series with x as a covariate
:class: schematic
```

*__Figure 1.__ Chronos-2 forecasts the label series with $x$ as a covariate known in the future, and prolearn trains nothing. (a) prolearn reads the median of 21 quantiles, clips it and thresholds it. (b) The published model patches each series, embeds the patches, and runs 12 blocks that attend along time within a series and across the series of a group (Ansari et al. 2025, [arXiv 2510.15821](https://arxiv.org/abs/2510.15821)). Its sizes come from its [config](https://huggingface.co/amazon/chronos-2/blob/main/config.json). The figure leaves out the residual sums and norms inside a block. {class}`prolearn.baselines.Chronos2Classifier` wraps it.*

Decide ($f$) reads one quantile. With $q_{0.5}(s, x_{1:t+H}, y_{1:t}) \in \mathbb R$ the median Chronos-2 forecasts for step $s$, for $s = t + 1, \ldots, t + H$:

$$
f(1 \mid s, x_{1:t+H}, y_{1:t}) = \min(1, \max(0, q_{0.5}(s, x_{1:t+H}, y_{1:t})))
$$
