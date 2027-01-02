# Algorithms

The Agents section names the agents the experiments run. Each pseudocode page gives one algorithm, with a link to the code that implements it. It defines its own symbols, with the space of each: $\mathbb Z$ holds the integers, $\mathbb R$ the real numbers, $\mathcal P(\mathcal A)$ the distributions on a set $\mathcal A$, and $\mathcal A^{\ast}$ its finite sequences. A schematic of each network is on its algorithm's page.

The pages share four steps, in a loop over time. A new sample, with its step, starts each pass through the loop. **Learn** ($u$) updates the parameters $\theta_{t}$, which the other steps use. **Perceive** ($h$) maps the samples the agent keeps to an internal representation. **Think** ($g$) updates that representation, and may read the data again, in as many loops as the agent takes. **Decide** ($f$) turns the representation into a prediction.

What separates perceive from think is what each computation reads. Perceive handles one sample at a time, or one patch or token. Think carries the representation across samples or steps: a Transformer's attention reads every token in the context, and a GRU passes its state from step to step. Each hidden layer of an MLP sees only one input and its step. So those layers are all part of perceive, however many there are, and an MLP does not think. Neither do the forests.

## Agents

An arm's name is its agent class, with prefixes and suffixes for its time features, its size and its mode. The tables below define each class once, as a model. The lists after them define the prefixes and suffixes, and how each class trains in batch and online. The agents follow [the agent pseudocode](learner.md), and the context agents follow [the context-agent pseudocode](context-learner.md), with [the GRU](gru.md) or [the Transformer](transformer.md) as the model.

**Feedforward agents.** Each predicts a sample from its own $x$ and time features.

```{container} learners
| Class | Agent |
| --- | --- |
| MLP | A multilayer perceptron, {class}`prolearn.nn.TorchMLPClassifier`, built on PyTorch, with two hidden layers of 32 units |
| Forest | Gradient-boosted trees, {class}`prolearn.ensemble.HistGradientBoostingClassifier`, which grows each tree with scikit-learn's `HistGradientBoostingClassifier`, up to 100 trees with at least 20 samples per leaf |
| Oblique Forest | Gradient-boosted trees with sparse oblique splits, {class}`prolearn.baselines.YDFObliqueClassifier`, from Google's YDF (Yggdrasil Decision Forests). Each split thresholds a sparse random projection of the inputs. |
```

**Context agents.** Each reads a context of recent samples, with their labels, and predicts a query.

```{container} learners
| Class | Agent |
| --- | --- |
| Transformer | A Transformer, {class}`prolearn.nn.TorchTransformerClassifier`, built on PyTorch. Each token holds one sample's $x$ and label, and a query token hides its label. Its attention rotates by each token's offset from the query, so it reads no time features |
| GRU | A gated recurrent network, {class}`prolearn.nn.TorchGRUClassifier`, built on PyTorch. It reads its context oldest first, one sample per step, then ticks on empty inputs from the context's last step to the query's step. It ticks once per step, so a query 5 steps ahead takes 5 ticks. A head joins its final state and the query's $x$. It reads no time features |
```

**Forecasters.** Each reads the labels as a series with $x$ as a covariate, one value per step, so it runs only with one sample per step.

```{container} learners
| Class | Agent |
| --- | --- |
| [DeepAR](deepar.md) | An autoregressive recurrent forecaster (Salinas et al. 2020), {class}`prolearn.baselines.DeepARClassifier`, from `neuralforecast`. At each checkpoint it trains from new parameters on the whole history, with $x$ as a known input, and forecasts each step's median |
| [Chronos-2](chronos2.md) | A forecaster pretrained on time series, {class}`prolearn.baselines.Chronos2Classifier`, from Amazon's `chronos-forecasting` with the `amazon/chronos-2` weights. At each checkpoint it reads the whole history in context, and each future's inputs as known covariates. It trains on nothing |
```

**Language models.** Each is pretrained and trains on nothing. At each checkpoint it reads the history as text, rows of $t$, $x$ and $y$, and labels each future's rows, following [the in-context pseudocode](in-context.md).

```{container} learners
| Class | Agent |
| --- | --- |
| Qwen3.5-0.8B | An open-weight model from Alibaba's Qwen team, {class}`prolearn.baselines.QwenClassifier`, served by vLLM on a GPU |
| Gemma 4 E2B | An open-weight model from Google DeepMind, {class}`prolearn.baselines.GemmaClassifier`, served by vLLM on a GPU |
| GPT-6.2 Astra | OpenAI's model at low reasoning effort, {class}`prolearn.baselines.AstraClassifier`, called through OpenAI's Responses API, whose FLOPs are unknown |
```

**Control agents.** Each acts, and its actions change what it sees next. They run on [the foraging task](../settings/foraging.md).

```{container} learners
| Class | Agent |
| --- | --- |
| [PLuC](control.md) | Prospective learning with control (Bai et al. 2026), {class}`prolearn.control.ProspectiveController`. It learns where its moves lead and what each position costs at each step, and plans 5 steps ahead with both |
```

**Time features.**

- **None**: it reads $x$ alone.
- **Fourier**, prefix *Pro-*: it also reads 50 harmonic time features, $\left(\sin \omega_{j} s, \cos \omega_{j} s\right)$ of its step $s$, with $\omega_{j} = \pi / j$ for $j = 1, \ldots, 25$. Where other time features run too, the suffix (Fourier) marks these.
- **Monomial**, prefix *Pro-* and suffix (monomial): the monomials $\tilde s, \ldots, \tilde s^{4}$ of its step, scaled to $\tilde s$ so that a window of steps maps to the range from -1 to 1, from {class}`prolearn.preprocessing.PolynomialTimeFeatures`, with no constant. The window runs from the first step to $T_{\mathrm{h}}$ steps past the latest step seen, so it uses $T_{\mathrm{h}}$ but not $T$. No window exists at $t = 0$, so these arms skip that checkpoint.
- **Rotary**: a Transformer with rotary attention on each sample's step, so a query sees its offset to every context sample. It reads no time features. The Transformer uses harmonic frequencies. The arms with the prefix *RoPE-* use the usual geometric ones.

**Size.**

- **No suffix**: about as many parameters as Pro-MLP. The Transformer has 16 dimensions, one head, one block with a feedforward layer of 48, and a context of 64 samples. That gives 2,658 parameters, against Pro-MLP's 2,786 and MLP's 1,186. DeepAR has one recurrent layer of 24 units (#250).
- **(large)**: the default sizes. DeepAR (large) has two recurrent layers of 128 units.

**Batch.** No prefix. At each checkpoint the agent trains from new parameters on every sample so far, and keeps those parameters until the next checkpoint.

- Early stopping holds out a random 20% of the steps, finds the epoch or tree count with the least held-out loss, then trains that long on every sample. A Pro- arm holds out its latest 20% of steps instead.
- The MLP trains by SGD with momentum at a constant rate of 0.3. On switching with Poisson samples and on hierarchical Markov it has one hidden layer of 52 units, and trains by AdaGrad at a rate of 0.3 with weight decay 0.03.
- The Forest boosts up to 100 new trees at each checkpoint. The Oblique Forest boosts up to 45, of 31 leaves each, at a rate of 0.05, and tries 1000 sparse directions per node.
- The Transformer and GRU train on contexts of 64 samples, each paired with later samples up to $T_{\mathrm{h}}$ steps ahead. Early stopping holds out their latest 20% of steps. The GRU on switching with one sample per step has no early stopping, and trains for 100 epochs.
- Monomial features update their window at each checkpoint.

**Online.** Prefix *O*. At each step with samples the agent updates from its last parameters on a buffer of its latest samples, which the MLP counts in steps.

- OMLP's buffer holds the samples of its latest 8 steps. It holds out a random 20% of the steps that have samples, rounded up, or the latest 20% for a Pro- arm. It searches up to 10 epochs of AdaGrad on the other steps, scores each by the cross-entropy on the held-out steps, then takes the best epoch count, possibly none, on the whole buffer. With samples at only one step, it takes one epoch. AdaGrad steps at a constant rate of 0.1.
- OForest is a different model built for streams: an adaptive random forest of 100 Hoeffding trees (Gomes et al. 2017), {class}`prolearn.baselines.ARFClassifier`, from River. It learns each sample once, as it arrives, and replaces a tree whose errors drift. With monomial features it computes each sample's features once, under the window when it arrives.
- OTransformer and OGRU take one gradient step per update on their latest 64 samples as queries, each with a context that ends at an offset drawn from the evaluation's weights.
- Monomial features update their window at every step, and the buffer's features are recomputed.

**Training FLOPs.** The MLPs', Transformers' and GRUs' training FLOPs are measured by torch's FLOP counter. The trees' are estimated: the Forest's from its node counts, the OForest's from River's source and each tree's node snapshot, and the oblique boosted trees' from YDF's source and the fitted trees. DeepAR's are estimated by torch's FLOP counter, with oneDNN off so the counter sees the recurrent layer's matrix products.

## Pseudocode

```{toctree}
:maxdepth: 1

learner
context-learner
gru
transformer
in-context
deepar
chronos2
control
```
