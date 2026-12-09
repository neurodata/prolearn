# Algorithms

The Learners section names the learners the experiments run. Each pseudocode page gives one algorithm, with a link to the code that implements it, in the symbols of [the notation page](notation.md).

## Learners

An arm's name is its learner class, with prefixes and suffixes for its mode, its time features and its size. The lists below define those, and the tables after them define each class once. The batch and online learners follow [the learner pseudocode](learner.md), and the context learners follow [the context-learner pseudocode](transformer.md).

**Mode.**

- **Batch**, no prefix: at each checkpoint it trains from new parameters on every sample so far, and keeps those parameters until the next checkpoint. Early stopping holds out a random 20% of the steps, finds the epoch or tree count with the least held-out loss, then trains that long on every sample.
- **Online**, prefix *O*: at each step with samples it updates from its last parameters on a buffer of its latest samples. OForest is the exception, a different model built for streams.

**Time features.**

- **None**: it reads $x$ alone.
- **Fourier**, prefix *Pro-*: it also reads 50 harmonic time features, $\left(\sin \omega_{j} t, \cos \omega_{j} t\right)$ with $\omega_{j} = \pi / j$ for $j = 1, \ldots, 25$. A Transformer adds them to each token. Where other time features run too, the suffix (Fourier) marks these.
- **Monomial**, prefix *Pro-* and suffix (monomial): the monomials $\tilde t, \ldots, \tilde t^{4}$ of {class}`prolearn.preprocessing.PolynomialTimeFeatures`, with no constant. Their window runs from the first step to $H$ steps past the latest step seen, so it uses $H$ but not $T$. A batch arm refits the window at each checkpoint. An online arm refits it at every step and recomputes its buffer's features. OForest computes each sample's features once, under the window when it arrives, since a Hoeffding tree learns each sample once. No window exists at $t = 0$, so these arms skip that checkpoint.
- **Legendre**, suffix (Legendre): the Legendre polynomials $P_{1}(\tilde t), \ldots, P_{4}(\tilde t)$ in place of the monomials, on the same window.
- **Rotary**, prefix *RoPE-*: a Transformer with rotary attention on each sample's step, so a query sees its offset to every context sample. It reads no time features.

A Pro- arm that stops early holds out its latest data instead of a random draw: the latest 20% of steps in batch, and the latest 2 samples for OMLP.

**Size.**

- **(small)**: about as many parameters as Pro-MLP. TF (small) has 16 dimensions, 2 heads, one block with a feedforward layer of 32, and a context of 8 samples. That gives 2,946 parameters with Fourier features and 2,146 without, against Pro-MLP's 2,786 and MLP's 1,186. DeepAR (small) has one recurrent layer of 24 units (#250).

**Feedforward learners.** Each predicts a sample from its own $x$ and time features.

| Class | Learner |
| --- | --- |
| MLP | A multilayer perceptron, {class}`prolearn.nn.TorchMLPClassifier`, with two hidden layers of 32 units. In batch it trains by SGD with momentum at a constant rate of 0.3, and its early stopping holds out a random 20% of steps. Online, its buffer holds its latest 8 samples. It holds out 2 at random, searches up to 10 AdaGrad steps on the other 6, then takes the best step count, possibly none, on all 8. AdaGrad steps at a constant rate of 0.1 |
| Forest | In batch, gradient-boosted trees, {class}`prolearn.ensemble.HistGradientBoostingClassifier`. At each checkpoint it boosts up to 100 new trees on the samples so far, with at least 20 samples per leaf. Online, OForest is an adaptive random forest of 100 Hoeffding trees (Gomes et al. 2017), {class}`prolearn.baselines.ARFClassifier`, from River. It learns each sample once, as it arrives, and replaces a tree whose errors drift |

**Context learners.** Each reads a context of recent samples, with their labels, and predicts a query.

| Class | Learner |
| --- | --- |
| TF | A Transformer, {class}`prolearn.nn.TorchTransformerClassifier`. Each token holds one sample's $x$ and label, and a query token hides its label. In batch, at each checkpoint it trains on contexts of 64 samples, each paired with later samples up to $H$ steps ahead, and early stopping holds out its latest 20% of steps. It predicts from its latest 64 samples. Its attention sees only the order of the tokens. Online, each update takes one gradient step on its latest 64 samples as queries, each with a context that ends at an offset drawn from the evaluation's weights |
| GRU | A gated recurrent network of 64 units, {class}`prolearn.nn.TorchGRUClassifier`, trained as the TF. It reads the order of its context and each query's offset from its latest sample, but no step. Pro-GRU adds each step's time features to every input, as Pro-TF does |

**Forecasters.** Each reads the labels as a series with $x$ as a covariate, one value per step, so it runs only with one sample per step.

| Class | Learner |
| --- | --- |
| DeepAR | An autoregressive recurrent forecaster (Salinas et al. 2020), {class}`prolearn.baselines.DeepARClassifier`, from `neuralforecast`. At each checkpoint it trains from new parameters on the whole history, with $x$ as a known input, and forecasts each step's median |
| Chronos-2 | A forecaster pretrained on time series, {class}`prolearn.baselines.Chronos2Classifier`. At each checkpoint it reads the whole history in context, and each future's inputs as known covariates. It trains on nothing |

**Language models.** Each is pretrained, trains on nothing, and reads the whole history at each checkpoint.

| Class | Learner |
| --- | --- |
| LLM | A language model that reads the history as text, rows of $t$, $x$ and $y$, and labels each future's rows, following [the in-context pseudocode](in-context.md). Astra is OpenAI's GPT-6.2 Astra at low reasoning effort, {class}`prolearn.baselines.AstraClassifier`, whose FLOPs are unknown. Qwen, {class}`prolearn.baselines.QwenClassifier`, and Gemma, {class}`prolearn.baselines.GemmaClassifier`, are open-weight models on a GPU |

**Training FLOPs.** The MLPs', Transformers' and GRUs' training FLOPs are measured by torch's FLOP counter. The trees' are estimated: the Forest's from its node counts, the OForest's from River's source and each tree's node snapshot, and the oblique boosted trees' from YDF's source and the fitted trees. DeepAR's are estimated by torch's FLOP counter, with oneDNN off so the counter sees the recurrent layer's matrix products.

## Pseudocode

```{toctree}
:maxdepth: 1

notation
learner
transformer
in-context
evaluate
tuning
```
