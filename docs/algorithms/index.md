# Algorithms

The table names each learner the experiments run. Each page below gives one algorithm as pseudocode, with a link to the code that implements it, in the notation at the end.

## Learners

The MLPs are multilayer perceptrons, {class}`prolearn.nn.TorchMLPClassifier`, with two hidden layers of 32 units, trained by SGD in batch and by AdaGrad online. The trees are gradient-boosted trees, {class}`prolearn.ensemble.HistGradientBoostingClassifier`, and an adaptive random forest, {class}`prolearn.benchmarks.ARFClassifier`, from River. The Transformers, {class}`prolearn.nn.TorchTransformerClassifier`, and the GRUs, {class}`prolearn.nn.TorchGRUClassifier`, read a context of recent samples. Two forecasters run in their own environments as baselines. The figures name them as follows. Where polynomial time features also run, Pro-MLP and Pro-OMLP are called Pro-MLP (Fourier) and Pro-OMLP (Fourier).

| Name | Learner |
| --- | --- |
| MLP | Batch ([the batch learner](learner.md)). At each checkpoint it trains from new weights on every sample so far, and keeps those weights until the next checkpoint. Classical early stopping chooses how long it trains: it holds out a random 20% of steps, trains on the rest, and finds the epoch count with the least held-out loss. It then trains that many epochs from new weights on every sample. It trains by SGD with momentum at a constant rate of 0.3. It reads $x$ alone |
| Pro-MLP | Prospective MLP: the MLP, also reading 50 harmonic time features, $\left(\sin \omega_{j} t, \cos \omega_{j} t\right)$ with $\omega_{j} = \pi / j$ for $j = 1, \ldots, 25$. It stops early by the latest data instead: it holds out the latest 20% of steps, chooses the epoch count with the least held-out loss, then refits on every sample for that many epochs |
| OMLP | Online ([the online learner](learner.md)). At each step with samples it updates on its latest 8 samples, with classical early stopping: it holds out 2 of them at random, searches up to 10 AdaGrad steps on the other 6, then takes the step count with the least held-out loss, possibly none, on all 8. AdaGrad steps at a constant rate of 0.1, scaled for each weight by the sum of its past squared gradients. It reads $x$ alone |
| Pro-OMLP | Prospective OMLP: the OMLP, also reading the same time features. It holds out its latest 2 samples instead of a random 2 |
| Pro-MLP (Legendre) | The Pro-MLP, reading polynomial time features, {class}`prolearn.preprocessing.PolynomialTimeFeatures`, in place of harmonic ones: Legendre polynomials $P_{1}(\tilde t), \ldots, P_{4}(\tilde t)$, with no constant, on the fixed window $(0, T + H)$ |
| Pro-MLP (mono, fit + H) | The Pro-MLP, reading monomials $\tilde t, \ldots, \tilde t^{4}$ on a window refitted at each checkpoint, from the first training step to $H$ steps past the last. It uses $H$ but not $T$. It has no window at $t = 0$, so it skips that checkpoint |
| Pro-MLP (Legendre, fit + H) | The Pro-MLP, reading Legendre polynomials on the same refitted window as Pro-MLP (mono, fit + H). It skips $t = 0$ too |
| Pro-OMLP (mono, fit + H) | The Pro-OMLP, with the features of Pro-MLP (mono, fit + H). Its window is refitted at every step, from the first step seen to $H$ steps past the latest. Each update recomputes the features of its 8 buffered samples under the current window. It skips $t = 0$ |
| Forest | Batch, as the MLP: gradient-boosted trees. At each checkpoint it boosts new trees on the samples so far. Classical early stopping chooses the number of trees, up to 100: it holds out a random 20% of steps, boosts on the rest, and finds the tree count with the least held-out loss. It then boosts that many trees on every sample. Each leaf holds at least 20 samples. It reads $x$ alone |
| Pro-Forest | Prospective Forest: the Forest, also reading the same time features. It holds out the latest 20% of steps instead, then refits the chosen number of trees on every sample |
| OForest | Online, an adaptive random forest of 100 Hoeffding trees (Gomes et al. 2017). It learns each sample once, as it arrives. It replaces a tree whose errors drift. It reads $x$ alone |
| Pro-OForest | Prospective OForest: the OForest, also reading the same time features |
| TF | Batch, as the MLP. Each token holds one sample's $x$ and label, and a query token hides its label. At each checkpoint it trains from new weights on contexts of 64 samples, each paired with later samples up to $H$ steps ahead. Prospective early stopping chooses the epoch count, as for Pro-MLP, though TF reads no time. It predicts from its latest 64 samples. Its attention sees only the order of the tokens |
| Pro-TF | Prospective TF: the TF, with the same time features as Pro-MLP added to each token. Its attention still sees only the order of the tokens |
| RoPE-TF | The TF, with rotary attention on each sample's step, so a query sees its offset to every context sample |
| OTF | Online, the same Transformer. At each step with samples it takes one gradient step on its latest 64 samples as queries. Each query's context ends at an offset drawn from the evaluation's weights |
| Pro-OTF | Prospective OTF: the OTF, with time features on each token as for Pro-TF |
| RoPE-OTF | The OTF, with rotary attention on steps as for RoPE-TF |
| GRU | Batch, as the TF, with a gated recurrent network of 64 units in place of the Transformer. It reads the order of its context and each query's offset from its latest sample, but no step |
| OGRU | Online, the same GRU, updated as the OTF is |
| Chronos-2 | A pretrained forecaster, {class}`prolearn.benchmarks.Chronos2Classifier`. At each checkpoint it reads the whole history in context, the labels as a series with $x$ as a covariate, and trains on nothing |
| DeepAR | An autoregressive recurrent forecaster (Salinas et al. 2020), {class}`prolearn.benchmarks.DeepARClassifier`, from `neuralforecast`. At each checkpoint it trains from new weights on the whole history, the labels as a series with $x$ as a known input, and forecasts each step's median. It needs one sample per step |

**Training FLOPs.** The MLPs', Transformers' and GRUs' training FLOPs are measured by torch's FLOP counter. The trees' are estimated: the Forest's from its node counts, and the OForest's from River's source and each tree's node snapshot. DeepAR's are estimated by torch's FLOP counter, with oneDNN off so the counter sees the recurrent layer's matrix products.

## Pseudocode

```{toctree}
:maxdepth: 1

learner
transformer
evaluate
```

## Notation

### Learners and evaluation

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal X$ | input space |
| $\mathcal Y$ | label space, a finite set |
| $\mathbb Z$ | integers. $\mathbb Z_{>0}$ is $\lbrace 1, 2, \ldots\rbrace$, and $\mathbb Z_{\ge 0}$ adds 0 |
| $\mathbb R$ | real numbers |
| $\mathcal A^*$ | finite sequences over a set $\mathcal A$ |
| $\mathcal P(\mathcal A)$ | probability distributions on a set $\mathcal A$ |
| $T \in \mathbb Z_{>0}$ | number of steps |
| $t, s, r \in \lbrace 1, \ldots, T\rbrace$ | time steps |
| $\Delta \in \mathbb Z_{>0}$ | future offset |
| $x_{t} \in \mathcal X$, $y_{t} \in \mathcal Y$ | input and label at step $t$ |
| $\hat y_{t} \in \mathcal Y$ | predicted label for step $t$ |
| $d \in \mathbb Z_{\ge 0}$ | number of time features |
| $\Phi$ | time embeddings, the set $\lbrace \phi(t) : t \in \mathbb Z_{>0}\rbrace \subset \mathbb R^{d}$ |
| $\phi : \mathbb Z_{>0} \to \Phi$ | time features: harmonic $(\sin \omega_{j} t, \cos \omega_{j} t)$ for $j = 1, \ldots, J$, polynomial $(P_{1}(\tilde t), \ldots, P_{D}(\tilde t))$, or empty, with $d = 0$ |
| $D \in \mathbb Z_{>0}$, $P_{k}$ | the degree of polynomial features, and the polynomial of degree $k$: the power $\tilde t^{k}$, or the Legendre polynomial |
| $\tilde t \in \mathbb R$ | the step scaled by a window $(a, b)$: $\tilde t = 2 (t - a) / (b - a) - 1$, so the window maps to $[-1, 1]$ |
| $J = d/2 \in \mathbb Z_{>0}$, $j \in \lbrace 1, \ldots, J\rbrace$ | number of harmonic frequencies, and its index |
| $\omega_{j} \in (0, \pi]$ | harmonic frequency, $\omega_{j} = \pi / j$ |
| $\mathcal D_{s:t} \in (\Phi \times \mathcal X \times \mathcal Y)^*$ | the samples of steps $s$ through $t$, with their time features: $(\phi(r), x_{r}, y_{r})$ for $r = s, \ldots, t$ |
| $\Theta$ | parameter space of $f$ |
| $\theta_{t} \in \Theta$ | parameters after step $t$ |
| $f : \Phi \times \mathcal X \times \Theta \to \mathcal P(\mathcal Y)$ | predictive distribution of the label, written $f(\cdot \mid \phi(t), x; \theta)$ |
| $\ell : \mathcal P(\mathcal Y) \times \mathcal Y \to [0, \infty)$ | training loss, such as cross-entropy |
| $\mathrm{predict} : \Theta \times \Phi \times \mathcal X \to \mathcal Y$ | the predict ($f$) step: $\arg\max_{y} f(y \mid \phi(s), x; \theta)$ |
| $\mathrm{fit} : \Theta \times (\Phi \times \mathcal X \times \mathcal Y)^* \to \Theta$ | training from starting parameters, with early stopping |
| $\mathcal C \subseteq \lbrace 0, \ldots, T\rbrace$ | checkpoints, the steps at which the learner is evaluated. Checkpoint 0 evaluates $\theta_{0}$, before any data |
| $m \in \mathbb Z_{>0}$ | the buffer size, in steps: $m = t$ for a batch learner. A range $\mathcal D_{s:t}$ with $s < 1$ starts at step 1, as for an online learner while $t < m$ |
| $\mathcal U \subseteq \lbrace 1, \ldots, T\rbrace$ | the update steps, at which learn ($g$) calls $\mathrm{fit}$ |
| $N_{t} \in \mathbb Z_{\ge 0}$, $n \in \lbrace 1, \ldots, N_{t}\rbrace$ | number of samples at step $t$, and its index, when a step has several or none |
```

### Fit only

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal S \in (\Phi\times\mathcal X\times\mathcal Y)^{\ast}$ | the samples a fit trains on, in step order |
| $I \in \mathbb Z_{>0}$, $i \in \lbrace 0, \ldots, I\rbrace$ | the most iterations, and the iteration index. An iteration is an epoch for a batch MLP, a tree for the boosted trees, and one epoch over the buffer for the online MLP, one optimizer step when the buffer fits in one batch |
| $\theta^{(0)} \in \Theta$ | the starting parameters of a fit: $\theta_{0}$ for a batch fit, $\theta_{t-1}$ for the online MLP |
| $\theta^{(i)} \in \Theta$ | parameters after iteration $i$ of a fit. For the trees, the first $i$ trees |
| $\mathcal D^{\mathrm{i}}, \mathcal D^{\mathrm{o}}$ | the held-in and held-out samples of a fit |
| $r \in \mathbb Z_{>0}$ | the number of held-out samples |
| $\mathrm{update}(\theta, \mathcal S) \in \Theta$ | the parameters one iteration on from $\theta$, on samples $\mathcal S$ |
| $L_{i} \in [0, \infty]$ | held-out loss after iteration $i$. A batch fit sets $L_{0} = \infty$ |
| $m_{i} \in [0, \infty]$ | the least held-out loss through iteration $i$ |
| $\bar I \in \lbrace 0, \ldots, I\rbrace$ | the last iteration the early stop ran |
| $i^{\ast} \in \lbrace 0, \ldots, I\rbrace$ | the iteration with the least $L_{i}$ |
| $Q \in \mathbb Z_{>0} \cup \lbrace \infty \rbrace$ | patience. $Q = \infty$ searches all $I$ iterations |
| $\delta \in [0, \infty)$ | tolerance |
```

### Context learners

Used by {doc}`the context learners <transformer>`. A context learner also uses $H$ and $w_{\Delta}$ from the evaluation table, to choose its training offsets. The symbol $f$ keeps its role, with the signature below. A sample keeps its raw step in place of its time features: $\mathcal D_{t:t} = \left(t, x_{t}, y_{t}\right)$.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal T$ | timestamped samples, the set $\mathbb Z_{>0} \times \mathcal X \times \mathcal Y$ of a step, an input and a label |
| $C \in \mathbb Z_{>0}$ | context length, the number of samples a context holds |
| $\mathcal K_{r} \in \mathcal T^{\ast}$ | context at step $r$: the latest $C$ samples through $r$, each as $\left(s, x_{s}, y_{s}\right)$ with its raw step $s$ |
| $f : \mathbb Z_{>0} \times \mathcal X \times \mathcal T^{\ast} \times \Theta \to \mathcal P(\mathcal Y)$ | the context learner's predictive distribution of a query's label at step $s$ with input $x$, given a context $\mathcal K$, written $f(\cdot \mid s, x, \mathcal K; \theta)$ |
| $B \in \mathbb Z_{>0}$ | the number of queries in an online update |
| $\Delta_{s} \in \lbrace 1, \ldots, H\rbrace$ | offset drawn for the online context learner's training query at step $s$ |
```
