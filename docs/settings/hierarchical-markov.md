# Hierarchical Markov

Scenario 3 of De Silva et al. (NeurIPS 2024, arXiv 2411.00109), as their code draws it. Each sample has two coordinates, each 1 to 2 in size, so it falls in one of four quadrants. A task gives one quadrant label 0 and the next quadrant label 1, going around the square, and each task shifts this one quadrant over. Tasks switch in blocks of 20 steps. The first 10 steps of a block start on one task and may jump to a second task, with probability 0.2 per step, and then stay. The last 10 steps hold a third task. The quadrant and the step's place in its block fix the label, so the Bayes risk is 0. Without the step, the quadrants in the middle of the cycle hold both labels. {func}`prolearn.datasets.make_hierarchical_markov` draws the stream and defines it exactly.

- **`hierarchical-markov`** holds one sample per step.

Each run lasts $T = 500$ steps and is scored every 50 steps from step 0. Prospective risk weighs a horizon of $H = 200$ steps. Its arms are Pro-MLP and MLP at the tuned recipe.
