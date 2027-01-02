# Without time, DQN waits at one patch

On the [foraging task](../settings/foraging.md), two patches pay in turn, so the best policy moves between them. [DQN](https://arxiv.org/abs/1312.5602) that sees its cell but not the time cannot tell which patch pays. It settles on one patch and stays, and its loss levels off where the best policy without time does, far above the best policy.

```{include} figures/r10-control.inc
```

When DQN starts to learn, it first does worse than moving at random, since it stops where no food is. It then finds a patch and its loss falls steeply to the level of the best policy without time. Of the five seeds, four end there. One of those leaves and returns to its patch late in the run, which widens the band. The fifth never settles: it keeps stepping on and off a patch, and ends well above the others.

**The learner** is [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)'s DQN. [Its page](../algorithms/dqn.md) gives its pseudocode. It learns from a batch of 32 past steps at every step after the first 200, and takes no random actions after them. Its discount is 0.9 and its network has two hidden layers of 32. The step size, $10^{-3}$, and the 50 steps between copies of the target network come from a sweep of 9 settings on 20 other seeds.

**Reproduce.**

```{include} figures/control-reproduce.inc
```
