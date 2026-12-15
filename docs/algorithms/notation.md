# Notation

These symbols are shared by more than one pseudocode page. A symbol that only one algorithm uses is defined on that algorithm's page. Each symbol carries its space: a scalar, vector, matrix or array is in a set, as in $x \in \mathcal X$, and a function has a domain and a codomain, as in $\phi : \mathbb Z_{>0} \to \Phi$. Script letters, $\mathbb Z$, $\mathbb R$, $\Phi$ and $\Theta$ are sets.

## Learners and evaluation

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $P \in \mathbb Z_{>0}$ | the input's width |
| $\mathcal X \subseteq \mathbb R^{P}$ | input space |
| $\mathcal Y$ | label space, a finite set |
| $\mathbb Z$ | integers. $\mathbb Z_{>0}$ is $\lbrace 1, 2, \ldots\rbrace$, and $\mathbb Z_{\ge 0}$ adds 0 |
| $\mathbb R$ | real numbers |
| $\mathcal A^{\ast}$ | finite sequences over a set $\mathcal A$ |
| $\mathcal P(\mathcal A)$ | probability distributions on a set $\mathcal A$ |
| $T \in \mathbb Z_{>0}$ | number of steps |
| $t \in \lbrace 0, \ldots, T\rbrace$ | the latest step the learner has seen, with 0 before any data |
| $s, r \in \mathbb Z_{>0}$ | time steps, past or future |
| $H \in \mathbb Z_{>0}$ | the horizon, the number of future steps scored |
| $\Delta \in \lbrace 1, \ldots, H\rbrace$ | future offset |
| $w_{\Delta} \in [0, 1]$ | the weight of offset $\Delta$. The $H$ weights sum to 1 |
| $K \in \mathbb Z_{>0}$, $k \in \lbrace 1, \ldots, K\rbrace$ | the number of futures drawn from a checkpoint, and the future's index |
| $x \in \mathcal X$, $y \in \mathcal Y$ | a sample's input and label |
| $x_{s} \in \mathcal X$, $y_{s} \in \mathcal Y$ | input and label at step $s$ |
| $x_{s}^{(k)} \in \mathcal X$, $y_{s}^{(k)} \in \mathcal Y$ | input and label at step $s$ of future $k$ |
| $\hat y_{s}, \hat y_{s}^{(k)} \in \mathcal Y$ | predicted label for step $s$, of the stream or of future $k$ |
| $\hat R_{t} \in [0, 1]$ | prospective risk at checkpoint $t$, as {ref}`evals <evals>` defines it |
| $d \in \mathbb Z_{\ge 0}$ | number of time features |
| $\Phi \subset \mathbb R^{d}$ | time embeddings, the values $\phi(s)$ and $\phi_{t}(s)$ take over $t$ and $s$ |
| $\phi : \mathbb Z_{>0} \to \Phi$ | time features of step $s$: harmonic $\left(\sin \omega_{j} s, \cos \omega_{j} s\right)$ for $j = 1, \ldots, J$, polynomial $\left(\tilde s, \ldots, \tilde s^{D}\right)$, or empty, with $d = 0$ |
| $\phi_{t} : \mathbb Z_{>0} \to \Phi$ | the time features fit to steps $1, \ldots, t$. Harmonic features ignore the fit, so $\phi_{t} = \phi$ |
| $D \in \mathbb Z_{>0}$ | the degree of polynomial features |
| $a, b \in \mathbb R$ | the first and last step of a polynomial window, with $a < b$ |
| $\tilde s \in \mathbb R$ | step $s$ scaled by the window: $\tilde s = 2 (s - a) / (b - a) - 1$, so the window maps to $[-1, 1]$ |
| $J = d/2 \in \mathbb Z_{>0}$, $j \in \lbrace 1, \ldots, J\rbrace$ | number of harmonic frequencies, and its index |
| $\omega_{j} \in (0, \pi]$ | harmonic frequency, $\omega_{j} = \pi / j$ |
| $\mathcal T = \mathbb Z_{>0} \times \mathcal X \times \mathcal Y$ | timestamped samples, each a step, an input and a label |
| $\mathcal D_{s:t} \in \mathcal T^{\ast}$ | the samples of steps $s$ through $t$, each with its raw step: $\left(r, x_{r}, y_{r}\right)$ for $r = s, \ldots, t$ |
| $h : \mathcal T^{\ast} \times \mathcal T^{\ast} \to \mathcal T^{\ast}$ | perceive: the buffer after adding the new step's samples and dropping the oldest step |
| $g : \Theta \times \mathcal T^{\ast} \to \Theta$ | learn: the parameters after training on the buffer |
| $\Theta$ | parameter space of $f$ |
| $\theta_{t} \in \Theta$ | parameters after step $t$ |
| $f : \Phi \times \mathcal X \times \Theta \to \mathcal P(\mathcal Y)$ | predictive distribution of the label, written $f(\cdot \mid \phi(t), x; \theta)$ |
| $\ell : \mathcal P(\mathcal Y) \times \mathcal Y \to [0, \infty)$ | training loss, such as cross-entropy |
| $\ell^{\mathrm o} : \mathcal P(\mathcal Y) \times \mathcal Y \to [0, \infty)$ | validation loss, the loss early stopping scores on the held-out samples: $\ell_{0\text{-}1}$ by default, or the cross-entropy |
| $\ell_{0\text{-}1} : \mathcal P(\mathcal Y) \times \mathcal Y \to \lbrace 0, 1\rbrace$ | 0-1 loss: $\ell_{0\text{-}1}(p, y) = 1$ when $\arg\max_{y'} p(y') \ne y$, else $0$ |
| $\mathrm{predict} : \Theta \times \Phi \times \mathcal X \to \mathcal Y$ | the predict ($f$) step: $\arg\max_{y} f(y \mid \phi(s), x; \theta)$ |
| $\mathrm{update} : \Theta \times (\Phi \times \mathcal X \times \mathcal Y)^{\ast} \to \Theta$ | training from starting parameters, with early stopping. Each sample enters with its time features in place of its step |
| $\mathcal C \subseteq \lbrace 0, \ldots, T\rbrace$ | checkpoints, the steps at which the learner is evaluated. Checkpoint 0 evaluates $\theta_{0}$, before any data |
| $m \in \mathbb Z_{>0}$ | the buffer size, in steps: $m = t$ for a batch learner. A range $\mathcal D_{s:t}$ with $s < 1$ starts at step 1, as for an online learner while $t < m$ |
| $\mathcal U \subseteq \lbrace 1, \ldots, T\rbrace$ | the update steps, at which learn ($g$) calls $\mathrm{update}$ |
| $N_{t} \in \mathbb Z_{\ge 0}$, $n \in \lbrace 1, \ldots, N_{t}\rbrace$ | number of samples at step $t$, and its index, when a step has several or none |
```

## Fit only

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $\mathcal S \in (\Phi \times \mathcal X \times \mathcal Y)^{\ast}$ | the samples a fit trains on, in step order. For a context learner, $\mathcal S \in \mathcal T^{\ast}$ |
| $I \in \mathbb Z_{>0}$, $i \in \lbrace 0, \ldots, I\rbrace$ | the most iterations, and the iteration index. An iteration is an epoch for a batch MLP, a tree for the boosted trees, and one epoch over the buffer for the online MLP, one optimizer step when the buffer fits in one batch |
| $\theta^{(0)} \in \Theta$ | the starting parameters of a fit: $\theta_{0}$ for a batch fit, $\theta_{t-1}$ for the online MLP |
| $\theta^{(i)} \in \Theta$ | parameters after iteration $i$ of a fit. For the trees, the first $i$ trees |
| $\mathcal D^{\mathrm{i}}, \mathcal D^{\mathrm{o}} \in (\Phi \times \mathcal X \times \mathcal Y)^{\ast}$ | the held-in and held-out samples of a fit, which split $\mathcal S$ |
| $v \in (0, 1)$ | the held-out share of the units |
| $r \in \mathbb Z_{>0}$ | the number of held-out units: steps in batch, samples online |
| $\mathrm{iterate} : \Theta \times (\Phi \times \mathcal X \times \mathcal Y)^{\ast} \to \Theta$ | $\mathrm{iterate}(\theta, \mathcal S)$ is the parameters one iteration on from $\theta$, on samples $\mathcal S$ |
| $L_{i} \in [0, \infty]$ | held-out loss after iteration $i$: the mean over the held-out units of each unit's mean of $\ell^{\mathrm o}$. A batch fit sets $L_{0} = \infty$ |
| $m_{i} \in [0, \infty]$ | the least held-out loss through iteration $i$ |
| $\bar I \in \lbrace 0, \ldots, I\rbrace$ | the last iteration the early stop ran |
| $i^{\ast} \in \lbrace 0, \ldots, I\rbrace$ | the iteration with the least $L_{i}$ |
| $Q \in \mathbb Z_{>0} \cup \lbrace \infty \rbrace$ | patience. $Q = \infty$ searches all $I$ iterations |
| $I_{0} \in \lbrace 0, \ldots, I\rbrace$ | the fewest iterations the search may choose. Iterations before it count neither as chosen nor against patience |
| $\delta \in [0, \infty)$ | tolerance |
```

## Context learners

Used by {doc}`the context learner <context-learner>`, {doc}`the GRU <gru>` and {doc}`the Transformer <transformer>`. A context learner also uses $H$ and $w_{\Delta}$, to choose its training offsets. The symbol $f$ keeps its role, with the signature below. Its $\mathrm{update}$ and $\mathrm{iterate}$ take samples with their raw steps, so $\mathcal T$ replaces $\Phi \times \mathcal X \times \mathcal Y$ in their signatures.

```{container} notation
| Symbol | Meaning |
| --- | --- |
| $u : \mathcal T^{\ast} \to \mathcal T^{\ast}$ | infer: the context, the latest $C$ samples of the buffer |
| $C \in \mathbb Z_{>0}$ | context length, the number of samples a context holds |
| $\mathcal K_{r} \in \mathcal T^{\ast}$ | context at step $r$: the latest $C$ samples through $r$, each as $\left(s, x_{s}, y_{s}\right)$ with its raw step $s$ |
| $f : \mathbb Z_{>0} \times \mathcal X \times \mathcal T^{\ast} \times \Theta \to \mathcal P(\mathcal Y)$ | the context learner's predictive distribution of a query's label at step $s$ with input $x$, given a context $\mathcal K$, written $f(\cdot \mid s, x, \mathcal K; \theta)$ |
| $B \in \mathbb Z_{>0}$ | the number of queries in an online update |
| $\Delta_{s} \in \lbrace 1, \ldots, H\rbrace$ | offset drawn for the online context learner's training query at step $s$ |
| $t_{0} \in \lbrace 1, \ldots, t\rbrace$ | the step of the context's oldest sample |
| $L = \vert \mathcal Y \vert \in \mathbb Z_{>0}$ | the number of labels |
| $e : \mathcal Y \to \lbrace 0, 1\rbrace^{L}$ | one-hot code of a label |
| $M \in \mathbb Z_{>0}$ | the model's width: the GRU's state size, or the Transformer's token width |
```
