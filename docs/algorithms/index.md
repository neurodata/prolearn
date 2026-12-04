# Algorithms

The Learners section names the learners the experiments run. Each pseudocode page gives one algorithm, with a link to the code that implements it, in the symbols of [the notation page](notation.md).

## Learners

The MLPs are multilayer perceptrons, {class}`prolearn.nn.TorchMLPClassifier`, with two hidden layers of 32 units, trained by SGD in batch and by AdaGrad online. The trees are gradient-boosted trees, {class}`prolearn.ensemble.HistGradientBoostingClassifier`, and an adaptive random forest, {class}`prolearn.benchmarks.ARFClassifier`, from River. The Transformers, {class}`prolearn.nn.TorchTransformerClassifier`, and the GRUs, {class}`prolearn.nn.TorchGRUClassifier`, read a context of recent samples. Two forecasters run in their own environments as baselines, and a language model labels each future from the history in context. The batch and online learners follow [the learner pseudocode](learner.md), and the Transformers and GRUs follow [the context-learner pseudocode](transformer.md).

**Names.** A *Pro-* arm is its base learner, prospective: it also reads 50 harmonic time features, $\left(\sin \omega_{j} t, \cos \omega_{j} t\right)$ with $\omega_{j} = \pi / j$ for $j = 1, \ldots, 25$, and a Transformer adds them to each token. A Pro- arm that stops early holds out its latest data instead of a random draw: the latest 20% of steps in batch, and the latest 2 samples for OMLP. A suffix in parentheses names other time features, such as Pro-MLP (monomial), and where those run, the harmonic arms are called Pro-MLP (Fourier) and Pro-OMLP (Fourier). A *RoPE-* arm is a Transformer with rotary attention on each sample's step, so a query sees its offset to every context sample, and no time features.

An *O-* arm runs online: at each step with samples it updates from its last parameters on a buffer of its latest samples, instead of refitting from new parameters at each checkpoint. OForest is the exception, a different model built for streams.

| Name | Learner |
| --- | --- |
| MLP | Batch. At each checkpoint it trains from new parameters on every sample so far, and keeps those parameters until the next checkpoint. Classical early stopping chooses how long it trains: it holds out a random 20% of steps, trains on the rest, and finds the epoch count with the least held-out loss. It then trains that many epochs from new parameters on every sample. It trains by SGD with momentum at a constant rate of 0.3. It reads $x$ alone |
| OMLP | Its buffer holds its latest 8 samples. It stops early classically: it holds out 2 of them at random, searches up to 10 AdaGrad steps on the other 6, then takes the step count with the least held-out loss, possibly none, on all 8. AdaGrad steps at a constant rate of 0.1, scaled for each parameter by the sum of its past squared gradients. It reads $x$ alone |
| Pro-MLP (monomial) | Pro-MLP with polynomial time features, {class}`prolearn.preprocessing.PolynomialTimeFeatures`, in place of harmonic ones: the monomials $\tilde t, \ldots, \tilde t^{4}$, with no constant. Its window is refitted at each checkpoint $t$, from step 1 to $t + H$, whether or not those steps hold samples, so it uses $H$ but not $T$. It has no window at $t = 0$, so it skips that checkpoint |
| Pro-MLP (Legendre) | Pro-MLP (monomial) with the Legendre polynomials $P_{1}(\tilde t), \ldots, P_{4}(\tilde t)$ in place of the monomials, on the same window |
| Pro-OMLP (monomial) | Pro-OMLP with the features of Pro-MLP (monomial). Its window is refitted at every step, from the first step seen to $H$ steps past the latest. Each update recomputes the features of its 8 buffered samples under the current window. It skips $t = 0$ |
| Pro-OMLP (Legendre) | Pro-OMLP (monomial) with the Legendre polynomials of Pro-MLP (Legendre) in place of the monomials |
| Pro-TF (monomial) | TF with the features of Pro-MLP (monomial) on each token, at its step, on a window refitted at each checkpoint. It skips $t = 0$ |
| Pro-Forest (monomial) | Forest with the features of Pro-MLP (monomial), on a window refitted at each checkpoint. It skips $t = 0$ |
| Pro-OForest (monomial) | OForest with the features of Pro-MLP (monomial). Its window is refitted at every step, from the first step seen to $H$ steps past the latest. Each sample's features are computed once, under the window when it arrives, since a Hoeffding tree learns each sample once. It skips $t = 0$ |
| Forest | Batch, as the MLP: gradient-boosted trees. At each checkpoint it boosts new trees on the samples so far. Classical early stopping chooses the number of trees, up to 100: it holds out a random 20% of steps, boosts on the rest, and finds the tree count with the least held-out loss. It then boosts that many trees on every sample. Each leaf holds at least 20 samples. It reads $x$ alone |
| OForest | An adaptive random forest of 100 Hoeffding trees (Gomes et al. 2017). It learns each sample once, as it arrives. It replaces a tree whose errors drift. It reads $x$ alone |
| TF | Batch, as the MLP. Each token holds one sample's $x$ and label, and a query token hides its label. At each checkpoint it trains from new parameters on contexts of 64 samples, each paired with later samples up to $H$ steps ahead. Early stopping holds out its latest 20% of steps to choose the epoch count, as a Pro- arm does, though TF reads no time. It predicts from its latest 64 samples. Its attention sees only the order of the tokens |
| TF (small) | TF with about as many parameters as Pro-MLP: 16 dimensions, 2 heads, one block with a feedforward layer of 32, and a context of 8 samples in place of 64. It has 2,946 parameters with harmonic features and 2,146 without, against Pro-MLP's 2,786 and MLP's 1,186. Pro-TF (small) and RoPE-TF (small) are its Pro- and RoPE- arms |
| OTF | Each update takes one gradient step on its latest 64 samples as queries. Each query's context ends at an offset drawn from the evaluation's weights |
| GRU | Batch, as the TF, with a gated recurrent network of 64 units in place of the Transformer. It reads the order of its context and each query's offset from its latest sample, but no step |
| Chronos-2 | A pretrained forecaster, {class}`prolearn.benchmarks.Chronos2Classifier`. At each checkpoint it reads the whole history in context, the labels as a series with $x$ as a covariate, and trains on nothing |
| DeepAR | An autoregressive recurrent forecaster (Salinas et al. 2020), {class}`prolearn.benchmarks.DeepARClassifier`, from `neuralforecast`. At each checkpoint it trains from new parameters on the whole history, the labels as a series with $x$ as a known input, and forecasts each step's median. It needs one sample per step |
| Astra | OpenAI's GPT-6.2 Astra, at low reasoning effort, {class}`prolearn.benchmarks.AstraClassifier`. At each checkpoint it reads the whole history as text, rows of $t$, $x$ and $y$, and labels each future's rows of $t$ and $x$ in one call, following [the in-context pseudocode](in-context.md). It trains on nothing, and its FLOPs are unknown |

**Training FLOPs.** The MLPs', Transformers' and GRUs' training FLOPs are measured by torch's FLOP counter. The trees' are estimated: the Forest's from its node counts, and the OForest's from River's source and each tree's node snapshot. DeepAR's are estimated by torch's FLOP counter, with oneDNN off so the counter sees the recurrent layer's matrix products.

## Pseudocode

```{toctree}
:maxdepth: 1

notation
learner
transformer
in-context
evaluate
```
