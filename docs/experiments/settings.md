# Settings

A result rests on two things: the experiments that generate the data, and the eval that scores each learner on them.

## Synthetic experiments

Four simulated streams test the claims of the result pages. Two switch between two tasks, and two drift without repeating. Each pair has one sample per step in one setting, so the forecasters can read it as a series, and more in the other.

### Switching

Two tasks take turns. Each sees the same inputs, one number from one of two separate intervals. Task A labels the upper interval 1 and the lower interval 0, and task B flips both labels. The task switches every 10 steps, so the active rule depends on the time. {func}`prolearn.datasets.make_periodic` draws the stream and defines it exactly. It is the setting of Fig. 2 in Bai et al. (AGI 2025, arXiv 2507.07965).

- **`periodic-single`** holds one sample per step.
- **`periodic-poisson`** holds a Poisson number of samples per step, with mean 1, so some steps hold none.

Each run lasts $T = 500$ steps and is scored every 50 steps from step 0. Prospective risk weighs a horizon of $H = 200$ steps.

### Steep drift

Two classes sit on either side of a boundary that moves up at a constant rate, so the rule that maps an input to its label changes at every step and never repeats. Each class fills a unit interval 10 above or below the boundary, and the boundary moves 0.4 per step. {func}`prolearn.datasets.make_linear_drift` draws the stream and defines it exactly.

- **`linear-drift-steep`** holds 20 samples per step.
- **`linear-drift-steep-single`** holds one sample per step. Its runs are in progress (#233), and the pages add it when they land.

Each run lasts $T = 500$ steps and is scored every 50 steps from step 0. Prospective risk weighs a horizon of $H = 50$ steps, over which the boundary moves the whole gap between the classes. A boundary fitted midway between the classes at a checkpoint misplaces the lower class in the second half of the horizon. Its risk is a reference line on the drift figures. Tracking the drift without reading time does not beat it. Polynomial time features fit a window to the steps seen, so those arms skip the checkpoint at step 0.

## Evals

An eval scores a learner on an experiment's stream. Every result page uses the same eval, prospective risk.

### Prospective risk

At each checkpoint, the learner stops and predicts the future. Prospective risk is the share of its predictions that are wrong over the next $H$ steps, weighted uniformly over the steps and averaged over $K = 100$ futures that continue the stream from that checkpoint. A learner that guesses scores chance, 0.5, and one that knows the rule at every step scores the Bayes risk, 0 in every setting here. [Evaluating a learner](../algorithms/evaluate.md) gives the algorithm, and {func}`prolearn.model_selection.evaluate_over_time` computes it. Each seed draws one stream, shared by every learner, so arms pair by seed.

## Learners

[The Algorithms index](../algorithms/index.md) names and describes every learner. Pro- marks a learner that reads time features, and O an online learner. Fourier features are harmonic sinusoids of the step. Monomial features are powers of the step on a window that reaches $H$ steps past the latest one. Legendre polynomials on the same window span the same functions, but on drift they reached the Bayes risk later than monomials in batch and not at all online. The pages draw only monomials. RoPE- marks a Transformer that reads the step through rotary attention. The GRUs read each query's offset from the latest step in their context, so they read time too (#182).

## Reading the figures

Bold curves show the median over seeds, and shaded bands show the interquartile range. Neither is smoothed. Each arm runs 5 seeds, and each caption gives how many have landed. Color marks the model: blue the MLPs, red the trees, green the Transformers, orange the GRUs and purple DeepAR. A figure of one model draws it in red. Line style marks the mode, batch solid and online dashed. Time features other than Fourier or none take a lighter shade. Markers only tell apart arms that share a color and line style. Risk above chance is worse than a coin, so the risk axes stop a little above it, and bands above that are cut off.

An arm **leaves chance** by the pages' rule when its prospective risk over the last quarter of the run is below chance. Each seed gives its mean over the checkpoints in that quarter. The mean over seeds must be at least 0.05 below chance, and a one-sided $t$-test over seeds must put it below chance at level 0.05. The margin keeps out arms at chance whose seeds agree closely. [Generality](generality.md) applies the same test to a bar set per setting, what a learner without time can reach: chance on switching, and a boundary fitted midway on drift.

The figures draw the committed runs in `runs/<setting>/` of the arms that `runs/<setting>/status.toml` marks shown. `experiments/draw_pages.py` draws them from one map of each page to its arms, and each page lists the `experiments/run.py` commands that rerun its arms.
