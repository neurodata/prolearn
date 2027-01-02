# Prospective learning with control

The agent acts, and its actions decide where it is next. It learns what each position costs at each step, and plans its moves with that. This is the agent of [Bai et al. (2026)](https://proceedings.mlr.press/v331/bai26a.html), called PLuC, with one change: the paper's code gives its planner the true map from position and action to next position, and this agent learns the map from its own moves.

An agent sees the cost of the positions it visits alone. A plan passes through others, so the agent predicts their costs from the position and the step. That is the same prediction that {ref}`a regression agent <regression>` makes, with the position as its input. What control adds is the map, which says which positions a plan passes through.

(pluc)=
## The agent

**Input:**

- an environment that, at each step $s$, gives the position $x_{s} \in \mathcal X = \lbrace 0, \ldots, D_{x} - 1 \rbrace$ and its cost $y_{s} \in \mathbb R$, and takes an action $a_{s} \in \mathcal A = \lbrace 0, \ldots, D_{a} - 1 \rbrace$

**Output:**

- $a_{t} \in \mathcal A$ for each $t = 1, 2, \ldots$: actions

<!-- step: control.warm_up -->
<!-- step: control.learn_map -->
<!-- step: control.learn_step_costs -->
<!-- step: control.learn_cost_to_go -->
<!-- step: control.plan -->
<!-- step: control.act -->

> 1. **warm up:** **for** $s = 1, \ldots, T_{0}$ **do** take $a_{s} \in \mathcal A$ uniformly at random **end for**
> 2. **learn the map:** $M(x_{s}, a_{s}) \gets x_{s+1}$ for each $s < t$ in order `# a pair never tried stays put, M(x, a) = x`
> 3. **learn step costs:** fit $f(x_{s}, s)$ to $y_{s}$ by squared error, over each $s \le t$
> 4. **learn the cost-to-go:** fit $g(x_{s}, s)$ to $\sum_{k \ge 1,\, s + k \le t} \gamma^{k-1} y_{s+k}$ by squared error, over each $s < t$
> 5. **plan:**
>     - $V_{H}(x) \gets g(x, t + H)$ for each $x \in \mathcal X$
>     - **for** $\Delta = H - 1, \ldots, 0$ **do**, for each $x \in \mathcal X$ and $a \in \mathcal A$
>         - $Q_{\Delta}(x, a) \gets f(M(x, a), t + \Delta + 1) + \gamma V_{\Delta+1}(M(x, a))$
>         - $V_{\Delta}(x) \gets \min_{a} Q_{\Delta}(x, a)$
>
>     **end for**
> 6. **act:** take $\arg\min_{a} Q_{0}(x_{t}, a)$, observe the next position and cost, and go to step 2

where:

- $M : \mathcal X \times \mathcal A \to \mathcal X$ is the map, a table of $D_{x} D_{a}$ entries
- $f : \mathcal X \times \mathbb Z_{>0} \to \mathbb R$ predicts a position's cost at a step
- $g : \mathcal X \times \mathbb Z_{>0} \to \mathbb R$ predicts the discounted cost of all that follows, if the agent goes on as it has so far
- $T_{0} \in \mathbb Z_{>0}$ is the # of random steps, here 200
- $H \in \mathbb Z_{>0}$ is the # of steps in a plan, here 5
- $Q_{\Delta}(x, a)$ is the least predicted cost from position $x$ at step $t + \Delta$ after action $a$, and $V_{\Delta}(x)$ the least over the actions
- $\gamma \in [0, 1]$ is the discount, here 0.9

On the [foraging task](../settings/foraging.md), $D_{x} = 7$ and $D_{a} = 3$, so the map has 21 entries.

**The plan is exact.** Step 5 is dynamic programming. It finds the cheapest of all $D_{a}^{H}$ action sequences under $M$, $f$ and $g$ without listing them, because sequences that reach the same position at the same step share their best continuation. Its work grows as $D_{x} D_{a} H$.

**The two regressors.** $f$ and $g$ are separate copies of one regressor, trained from new parameters each time. Each takes the position, one-hot, and the features of its step, $\phi(s) / \sqrt{D_{\phi}}$, where $\phi$ gives $D_{\phi}$ time features. Without $\phi$ the agent sees no time. Each target has its mean subtracted and is divided by its standard deviation, and the predictions are scaled back.

**The last costs-to-go are cut short.** The sum in step 4 stops at step $t$, so the targets of the latest steps miss most of what follows. The agent trains on them all the same.

**Code.** {class}`prolearn.control.ProspectiveController` is the agent, steps 2 to 6. {func}`prolearn.control.control_over_time` runs it, with the warm-up of step 1.
