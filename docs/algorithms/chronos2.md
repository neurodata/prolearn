# Chronos-2

Chronos-2 is a forecaster pretrained on time series, from Amazon's `chronos-forecasting` with the `amazon/chronos-2` weights. It reads the labels as a series with $x$ as a covariate, one value per step. At each checkpoint it reads the whole history in context, and each future's inputs as known covariates. It trains on nothing.

(arch-chronos2)=
## Architecture: Chronos-2

```{image} architectures/chronos2.svg
:alt: Chronos-2, a pretrained encoder over patches of the label series with x as a covariate
:class: schematic
```

*__Figure 1.__ Chronos-2 forecasts the label series with $x$ as a covariate known in the future, and prolearn trains nothing. (a) prolearn reads the median of 21 quantiles, clips it and thresholds it. (b) The published model patches each series, embeds the patches, and runs 12 blocks that attend along time within a series and across the series of a group (Ansari et al. 2025, [arXiv 2510.15821](https://arxiv.org/abs/2510.15821)). Its sizes come from its [config](https://huggingface.co/amazon/chronos-2/blob/main/config.json). The figure leaves out the residual sums and norms inside a block. {class}`prolearn.baselines.Chronos2Classifier` wraps it.*

The figure's symbols, with one input and two labels:

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $y_{1:t} \in \lbrace 0, 1\rbrace^{t}$ | the labels through step $t$, the series to forecast |
| $x_{1:t+H} \in \mathbb R^{t+H}$ | the inputs through the horizon, the covariate series |
| $q_{0.5} \in \mathbb R^{H}$ | the median forecast of each future step |
| $\hat y_{t+1}, \ldots, \hat y_{t+H} \in \lbrace 0, 1\rbrace$ | the predicted labels |
| $\tau \in \mathbb R^{t+H}$, $m \in \lbrace 0, 1\rbrace^{t+H}$ | a series' time index, and its mask of observed values |
| $v \in \mathbb R^{768}$ | one patch's vector between blocks |
```
