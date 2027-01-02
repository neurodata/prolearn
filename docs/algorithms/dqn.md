# DQN

DQN learns the value of each action from replayed experience, and takes the action with the largest value. It is a baseline for control, run on {doc}`the foraging task <../settings/foraging>` with the code of [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3). It has no model of the task and makes no plan. The arm here sees its cell but not the time.

It takes three of the steps that {doc}`the agents <index>` share:

- **perceive ($h$)** maps the cell through two hidden layers to the internal representation, $z^{(2)}$
- **decide ($f$)** computes the value of each action from $z^{(2)}$, and takes the largest
- **learn ($u$)** updates the parameters $\theta$ on past transitions

It reads one step at a time and carries nothing between steps but its parameters, so it does not think.

(arch-dqn)=
## Architecture

```{image} architectures/dqn.svg
:alt: DQN, a two-layer ReLU network from the one-hot cell to one value per action, and the action with the largest value
:class: schematic
```

*DQN is a two-layer ReLU network on the cell $x_{s}$, one-hot. Its last layer gives one value per action, and the agent takes the action with the largest. It has 1,411 parameters. The target network is a second copy, with its own parameters $\theta^{-}$.*

For the cell $x_{s}$ at step $s$, the network computes:

$$
\begin{array}{rcll}
z^{(0)} & = & e(x_{s}) & \in \lbrace 0, 1 \rbrace^{D_{x}} \\
z^{(l)} & = & \mathrm{ReLU}(W_{l} z^{(l-1)} + c_{l}) & \in \mathbb R^{D_{z}}, \quad l = 1, \ldots, L \\
q(x_{s}, \cdot \, ; \theta) & = & W_{L+1} z^{(L)} + c_{L+1} & \in \mathbb R^{D_{a}}
\end{array}
$$

where $e$ is the one-hot code of a cell, $D_{x}$ is the # of cells (here 7), $D_{z}$ is the # of hidden units per layer (here 32), $L$ is the # of hidden layers (here 2), and $D_{a}$ is the # of actions (here 3). The parameters $\theta$ are the weights $W$ and biases $c$.

The value $q(x, a; \theta)$ estimates the discounted reward that follows action $a$ in cell $x$, if every later action is the best one.

(the-dqn-agent)=
## The agent

**Input:**

- an environment that takes an action $a_{s} \in \mathcal A$ at step $s$, and returns the reward $r_{s+1} \in \mathbb R$ and the next cell $x_{s+1} \in \mathcal X$, for finite sets $\mathcal A$ and $\mathcal X$. The reward is the negative cost, $r_{s} = -y_{s}$

**Output:**

- $\theta \in \Theta$ after each step: parameters, whose greedy policy is $\pi(x) = \arg\max_{a} q(x, a; \theta)$

initialize $\theta \in \Theta$ at random, $\theta^{-} \gets \theta$, and $\mathcal D \gets \emptyset$

> **for** $s = 1, 2, \ldots$ **do**
>
> 1. **act ($h$, $f$):** **if** $s \le T_{0}$ **then** draw $a_{s}$ uniformly from $\mathcal A$, **else** $a_{s} \gets \arg\max_{a} q(x_{s}, a; \theta)$ `# random through the warm-up, then greedy`
>     - observe $r_{s+1}$ and $x_{s+1}$, and add $(x_{s}, a_{s}, r_{s+1}, x_{s+1})$ to $\mathcal D$
> 2. **update the target:** **if** $s$ is a multiple of $C$ **then** $\theta^{-} \gets \theta$
> 3. **learn ($u$):** **if** $s > T_{0}$ **then**
>     - draw $N_{\mathrm{b}}$ transitions $(x, a, r, x')$ uniformly from $\mathcal D$, with replacement
>     - $\delta \gets q(x, a; \theta) - \left(r + \gamma \max_{a'} q(x', a'; \theta^{-})\right)$ for each `# the target is held fixed`
>     - take one Adam step in $\theta$ on the mean of $\ell(\delta)$ over the batch
>
> **end for**

where:

- $T_{0} \in \mathbb Z_{>0}$ is the # of warm-up steps (here 200)
- $C \in \mathbb Z_{>0}$ is the # of steps between copies to the target network (here 50)
- $N_{\mathrm{b}} \in \mathbb Z_{>0}$ is the batch size (here 32)
- $\gamma \in [0, 1)$ is the discount (here 0.9)
- $\mathcal D$, in $\left(\mathcal X \times \mathcal A \times \mathbb R \times \mathcal X\right)^{\ast}$, is the replay memory, which here keeps every transition
- $\ell : \mathbb R \to \mathbb R_{\ge 0}$ is the Huber loss, $\ell(\delta) = \delta^{2} / 2$ if $|\delta| < 1$, and $|\delta| - 1/2$ otherwise

**The target network.** The learn step moves $q$ toward a target that $q$ itself helps to set. Computing the target from an older copy, $\theta^{-}$, keeps it still for $C$ steps at a time.

**The first greedy action.** Learning starts after the action of step $T_{0} + 1$, so that action comes from the untrained network.

**No end.** The foraging task never ends, so every target includes the value of the next cell.

**The Adam step.** Its step size is $10^{-3}$. The package first scales the gradient down to norm 10 if it is longer.

**The score.** At a checkpoint $t$, the agent has learned from every transition up to $x_{t}$. Its greedy policy then runs on without learning, and is scored by its {ref}`prospective loss <prospective-loss>`. Through the warm-up, the score is that of random moves.

**What differs from the papers.** Mnih et al. ([2013](https://arxiv.org/abs/1312.5602)) introduced DQN without a separate target network. Mnih et al. (2015) added it, as [van Hasselt et al. (2015)](https://arxiv.org/abs/1509.06461) describe. The 2013 paper also takes random actions throughout, with a probability that falls to 0.1, and trains by RMSProp on the squared error. Here no action is random after the warm-up.

**Code.** [`baselines/dqn/train.py`](https://github.com/neurodata/prolearn/blob/main/baselines/dqn/train.py) wraps the task and scores the policy, and the package runs the steps above. {doc}`The control page <../experiments/control>` shows its runs.
