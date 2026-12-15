# Notation

These symbols are shared across the algorithms. The symbols of {ref}`the prospective learner <learner-notation>` and {ref}`the context learner <context-notation>` are on their own pages, as are those of each model. Each symbol carries its space: a scalar, vector, matrix or array is in a set, as in $x \in \mathcal X$, and a function has a domain and a codomain, as in $g : \Theta \times \mathcal T^{\ast} \to \Theta$. Script letters, $\mathbb Z$, $\mathbb R$ and $\Theta$ are sets.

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
| $\mathcal T = \mathbb Z_{>0} \times \mathcal X \times \mathcal Y$ | timestamped samples, each a step, an input and a label |
| $\mathcal D_{s:t} \in \mathcal T^{\ast}$ | the samples of steps $s$ through $t$, each with its raw step: $\left(r, x_{r}, y_{r}\right)$ for $r = s, \ldots, t$ |
| $h : \mathcal T^{\ast} \times \mathcal T^{\ast} \to \mathcal T^{\ast}$ | perceive: the buffer after adding the new step's samples and dropping the oldest step |
| $g : \Theta \times \mathcal T^{\ast} \to \Theta$ | learn: the parameters after training on the buffer |
| $\Theta$ | a learner's parameter space |
| $\theta_{t} \in \Theta$ | parameters after step $t$ |
| $\ell : \mathcal P(\mathcal Y) \times \mathcal Y \to [0, \infty)$ | training loss, such as cross-entropy |
| $\ell^{\mathrm o} : \mathcal P(\mathcal Y) \times \mathcal Y \to [0, \infty)$ | validation loss, the loss early stopping scores on the held-out samples: $\ell_{0\text{-}1}$ by default, or the cross-entropy |
| $\ell_{0\text{-}1} : \mathcal P(\mathcal Y) \times \mathcal Y \to \lbrace 0, 1\rbrace$ | 0-1 loss: $\ell_{0\text{-}1}(p, y) = 1$ when $\arg\max_{y'} p(y') \ne y$, else $0$ |
| $\mathcal C \subseteq \lbrace 0, \ldots, T\rbrace$ | checkpoints, the steps at which the learner is evaluated. Checkpoint 0 evaluates $\theta_{0}$, before any data |
| $m \in \mathbb Z_{>0}$ | the buffer size, in steps: $m = t$ for a batch learner. A range $\mathcal D_{s:t}$ with $s < 1$ starts at step 1, as for an online learner while $t < m$ |
| $\mathcal U \subseteq \lbrace 1, \ldots, T\rbrace$ | the update steps, at which learn ($g$) calls $\mathrm{update}$ |
```
