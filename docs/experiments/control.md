# Without time, DQN waits at one patch

On the [foraging task](../settings/foraging.md), two patches pay in turn, so the best policy moves between them. [DQN](https://arxiv.org/abs/1312.5602) that sees its cell but not the time cannot tell which patch pays. It settles on one patch and stays, and its loss levels off where the best policy without time does, far above the best policy.

```{image} /auto_examples/images/sphx_glr_plot_foraging_dqn_001.svg
:alt: Three panels on one time axis. The best policy moves between the patches throughout. One seed of DQN moves at random for 200 steps, then settles on patch B. The median prospective loss of DQN falls to the level of the best policy without time and stays there
```

_Top: the best policy's cell at each step. Middle: the cell of one DQN seed, the median one by its mean loss after the first 200 steps, which are random. Bottom: the prospective loss per step, the mean cost over the next 100 steps with the policy frozen. The line is the median over 5 seeds and the band is the interquartile range. Lower is better._

When DQN starts to learn, it first does worse than moving at random, since it stops where no food is. It then finds a patch and its loss falls steeply to the level of the best policy without time. Of the five seeds, four end there. One of those leaves and returns to its patch late in the run, which widens the band. The fifth never settles: it keeps stepping on and off a patch, and ends well above the others.

**The learner** is [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)'s DQN. It learns from a batch of 32 past steps at every step after the first 200, and takes no random actions after them. Its discount is 0.9 and its network has two hidden layers of 32. The step size, $10^{-3}$, and the 50 steps between copies of the target network come from a sweep of 9 settings on 20 other seeds.

**Reproduce.** From the repository's root, for each seed from 0 to 4:

```bash
uv run --project baselines/dqn --locked python baselines/dqn/train.py --seed 0 --out dqn-seed0.json
```

The script scores every 50 steps, and the figure's runs every 10.
