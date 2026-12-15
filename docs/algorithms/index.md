# Algorithms

The Learners section names the learners the experiments run. Each pseudocode page gives one algorithm, with a link to the code that implements it. It defines its own symbols, and [the notation page](notation.md) defines those shared across pages, with the space of each. A schematic of each network sits with its algorithm: [Pro-MLP and MLP](#arch-mlp), [the Transformer](#arch-transformer), [the GRU](#arch-gru), [Qwen](#arch-qwen) and [Gemma](#arch-gemma). [DeepAR](#arch-deepar) and [Chronos-2](#arch-chronos2) have no pseudocode page, so theirs are below.

## Learners

An arm's name is its learner class, with prefixes and suffixes for its time features, its size and its mode. The tables below define each class once, as a model. The lists after them define the prefixes and suffixes, and how each class trains in batch and online. The learners follow [the learner pseudocode](learner.md), and the context learners follow [the context-learner pseudocode](context-learner.md), with [the GRU](gru.md) or [the Transformer](transformer.md) as the model.

**Feedforward learners.** Each predicts a sample from its own $x$ and time features.

```{container} learners
| Class | Learner |
| --- | --- |
| MLP | A multilayer perceptron, {class}`prolearn.nn.TorchMLPClassifier`, built on PyTorch, with two hidden layers of 32 units |
| Forest | Gradient-boosted trees, {class}`prolearn.ensemble.HistGradientBoostingClassifier`, which grows each tree with scikit-learn's `HistGradientBoostingClassifier`, up to 100 trees with at least 20 samples per leaf |
| Oblique Forest | Gradient-boosted trees with sparse oblique splits, {class}`prolearn.baselines.YDFObliqueClassifier`, from Google's YDF (Yggdrasil Decision Forests). Each split thresholds a sparse random projection of the inputs. Its arms take the tuned recipe of {doc}`the tuning page <tuning>` |
```

**Context learners.** Each reads a context of recent samples, with their labels, and predicts a query.

```{container} learners
| Class | Learner |
| --- | --- |
| Transformer | A Transformer, {class}`prolearn.nn.TorchTransformerClassifier`, built on PyTorch. Each token holds one sample's $x$ and label, and a query token hides its label. Its attention rotates by each token's offset from the query, so it reads no time features |
| GRU | A gated recurrent network, {class}`prolearn.nn.TorchGRUClassifier`, built on PyTorch. It reads its context oldest first, one sample per step, then ticks on empty inputs from the context's last step to the query's step. A head joins its final state and the query's $x$. It reads no time features |
```

**Forecasters.** Each reads the labels as a series with $x$ as a covariate, one value per step, so it runs only with one sample per step.

```{container} learners
| Class | Learner |
| --- | --- |
| DeepAR | An autoregressive recurrent forecaster (Salinas et al. 2020), {class}`prolearn.baselines.DeepARClassifier`, from `neuralforecast`. At each checkpoint it trains from new parameters on the whole history, with $x$ as a known input, and forecasts each step's median |
| Chronos-2 | A forecaster pretrained on time series, {class}`prolearn.baselines.Chronos2Classifier`, from Amazon's `chronos-forecasting` with the `amazon/chronos-2` weights. At each checkpoint it reads the whole history in context, and each future's inputs as known covariates. It trains on nothing |
```

(arch-deepar)=
```{image} architectures/deepar.svg
:alt: DeepAR, an LSTM that reads the last label and the current x and outputs a Student-t
:class: schematic
```

*__Figure 1.__ DeepAR is an LSTM that reads the last label and the current $x$, and outputs a Student-t over the next label. In the future it feeds back its own mean. prolearn clips the median, which equals the mean, to the interval from 0 to 1 and thresholds it at one half. Two sizes run: the `neuralforecast` default, with 200,072 weights, and a small one of 2,768, near Pro-MLP's size. The figure feeds $y_{r-1}$ with $x_{r}$, as Salinas et al. (2020) define DeepAR. The alignment inside `neuralforecast`'s window code is not traced. {class}`prolearn.baselines.DeepARClassifier` wraps it.*

The figure's symbols, with one input and two labels:

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $x_{r} \in \mathbb R$, $y_{r} \in \lbrace 0, 1\rbrace$ | input and label at step $r$ |
| $v_{r} \in \mathbb R^{2}$ | the input of step $r$: the last label, or the last mean in the future, and $x_{r}$ |
| $\hat y_{t+\Delta} \in \lbrace 0, 1\rbrace$ | the predicted label at offset $\Delta \in \lbrace 1, \ldots, H\rbrace$ |
| $L \in \lbrace 1, 2\rbrace$, $d_{h} \in \lbrace 24, 128\rbrace$ | the number of LSTM layers, and each layer's width |
| $h_{r}, c_{r} \in \mathbb R^{d_{h}}$ | one layer's output and cell state. In (a), $h$ and $c$ stack all $L$ layers', in $\mathbb R^{L \times d_{h}}$ |
| $k_{r}, i_{r}, o_{r} \in (0, 1)^{d_{h}}$ | one layer's forget, input and output gates |
| $\tilde c_{r} \in (-1, 1)^{d_{h}}$ | one layer's candidate cell state |
| $W_{k}, W_{i}, W_{o}, W_{\tilde c} \in \mathbb R^{d_{h} \times (2 + d_{h})}$ | the first layer's weights. In the second layer they are in $\mathbb R^{d_{h} \times 2 d_{h}}$ |
| $W_{\mathrm{dec}} \in \mathbb R^{3 \times d_{h}}$ | weights from the top layer's output to the Student-t's three parameters |
| $\nu, \sigma \in \mathbb R_{>0}$, $\mu \in \mathbb R$ | the Student-t's degrees of freedom, scale and mean |
```

(arch-chronos2)=
```{image} architectures/chronos2.svg
:alt: Chronos-2, a pretrained encoder over patches of the label series with x as a covariate
:class: schematic
```

*__Figure 2.__ Chronos-2 forecasts the label series with $x$ as a covariate known in the future, and prolearn trains nothing. (a) prolearn reads the median of 21 quantiles, clips it and thresholds it. (b) The published model patches each series, embeds the patches, and runs 12 blocks that attend along time within a series and across the series of a group (Ansari et al. 2025, [arXiv 2510.15821](https://arxiv.org/abs/2510.15821)). Its sizes come from its [config](https://huggingface.co/amazon/chronos-2/blob/main/config.json). The figure leaves out the residual sums and norms inside a block. {class}`prolearn.baselines.Chronos2Classifier` wraps it.*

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

**Language models.** Each is pretrained and trains on nothing. At each checkpoint it reads the history as text, rows of $t$, $x$ and $y$, and labels each future's rows, following [the in-context pseudocode](in-context.md).

```{container} learners
| Class | Learner |
| --- | --- |
| Qwen3.5-0.8B | An open-weight model from Alibaba's Qwen team, {class}`prolearn.baselines.QwenClassifier`, served by vLLM on a GPU |
| Gemma 4 E2B | An open-weight model from Google DeepMind, {class}`prolearn.baselines.GemmaClassifier`, served by vLLM on a GPU |
| GPT-6.2 Astra | OpenAI's model at low reasoning effort, {class}`prolearn.baselines.AstraClassifier`, called through OpenAI's Responses API, whose FLOPs are unknown |
```

**Time features.**

- **None**: it reads $x$ alone.
- **Fourier**, prefix *Pro-*: it also reads 50 harmonic time features, $\left(\sin \omega_{j} s, \cos \omega_{j} s\right)$ of its step $s$, with $\omega_{j} = \pi / j$ for $j = 1, \ldots, 25$. Where other time features run too, the suffix (Fourier) marks these.
- **Monomial**, prefix *Pro-* and suffix (monomial): the monomials $\tilde s, \ldots, \tilde s^{4}$ of its scaled step $\tilde s$, from {class}`prolearn.preprocessing.PolynomialTimeFeatures`, with no constant. Their window runs from the first step to $H$ steps past the latest step seen, so it uses $H$ but not $T$. No window exists at $t = 0$, so these arms skip that checkpoint.
- **Rotary**: a Transformer with rotary attention on each sample's step, so a query sees its offset to every context sample. It reads no time features. The Transformer uses harmonic frequencies, and the prefix *RoPE-* marks the usual geometric ones.

**Size.**

- **No suffix**: about as many parameters as Pro-MLP. The Transformer has 16 dimensions, one head, one block with a feedforward layer of 48, and a context of 64 samples. That gives 2,658 parameters, against Pro-MLP's 2,786 and MLP's 1,186. DeepAR has one recurrent layer of 24 units (#250).
- **(large)**: the default sizes. RoPE-Transformer (large) has 64 dimensions, 4 heads, two blocks with feedforward layers of 256, and a context of 64 samples. DeepAR (large) has two recurrent layers of 128 units.

**Batch.** No prefix. At each checkpoint the learner trains from new parameters on every sample so far, and keeps those parameters until the next checkpoint.

- Early stopping holds out a random 20% of the steps, finds the epoch or tree count with the least held-out loss, then trains that long on every sample. A Pro- arm holds out its latest 20% of steps instead.
- The MLP trains by SGD with momentum at a constant rate of 0.3.
- The Forest boosts up to 100 new trees at each checkpoint.
- The Transformer and GRU train on contexts of 64 samples, each paired with later samples up to $H$ steps ahead. Early stopping holds out their latest 20% of steps.
- Monomial features refit their window at each checkpoint.

**Online.** Prefix *O*. At each step with samples the learner updates from its last parameters on a buffer of its latest samples.

- OMLP's buffer holds its latest 8 samples. It holds out 2 at random, the latest 2 for a Pro- arm, searches up to 10 AdaGrad steps on the other 6, then takes the best step count, possibly none, on all 8. AdaGrad steps at a constant rate of 0.1.
- OForest is a different model built for streams: an adaptive random forest of 100 Hoeffding trees (Gomes et al. 2017), {class}`prolearn.baselines.ARFClassifier`, from River. It learns each sample once, as it arrives, and replaces a tree whose errors drift. With monomial features it computes each sample's features once, under the window when it arrives.
- OTransformer and OGRU take one gradient step per update on their latest 64 samples as queries, each with a context that ends at an offset drawn from the evaluation's weights.
- Monomial features refit their window at every step, and the buffer's features are recomputed.

**Training FLOPs.** The MLPs', Transformers' and GRUs' training FLOPs are measured by torch's FLOP counter. The trees' are estimated: the Forest's from its node counts, the OForest's from River's source and each tree's node snapshot, and the oblique boosted trees' from YDF's source and the fitted trees. DeepAR's are estimated by torch's FLOP counter, with oneDNN off so the counter sees the recurrent layer's matrix products.

## Pseudocode

```{toctree}
:maxdepth: 1

notation
learner
context-learner
gru
transformer
in-context
tuning
```
