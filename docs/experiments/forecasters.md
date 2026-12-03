# Forecasters

Chronos-2 and DeepAR forecast a series of labels from its past values. Chronos-2 is a pretrained forecaster that reads the whole history in context and trains on nothing. DeepAR (Salinas et al. 2020) is a recurrent forecaster that trains from new weights at each checkpoint. [The Algorithms index](../algorithms/index.md) describes both. They read past values, but they are not prospective learners, so they have a page of their own. Each reads one value per step, so they run only on the periodic task with one sample per step.

**Setting.** Two tasks take turns every 10 steps, as on [the Poisson page](periodic-sampling.md), and each step holds exactly one sample. {func}`prolearn.datasets.make_periodic` draws the stream.

**Evaluation.** Each run lasts 500 steps and is scored every 50 steps from step 0. At each checkpoint, prospective risk averages $K = 100$ futures of $H = 200$ steps, with uniform weights over the steps. Each seed draws one stream of 700 steps, shared by every learner. The setting runs 3 seeds. The forecasters run beside the MLPs and the trees. The Transformers and GRUs of this setting are on [the context learners page](context-learners.md).

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time, for the arms that end significantly below chance](figures/periodic-single-risk.svg)

_**Figure 1.** DeepAR falls unevenly and ends above Pro-MLP. Left: the label each task gives each input interval. Top right: the active task at each step. Bottom right: prospective risk, the mean of 3 seeds in bold and each seed thin. Pro- arms read harmonic time features, and O marks an online learner. Dotted: chance. Dashed: Bayes risk. Single seeds above 0.6 are cut off at the top._

![Left: the label each task gives each input interval. Right: the active task at each step, above prospective risk over time, for the arms that do not end significantly below chance](figures/periodic-single-risk-fails.svg)

_**Figure 2.** Chronos-2 stays at chance, with the MLPs and the trees that ignore time. Panels and lines as in Figure 1. Their risk against training FLOPs is [here](figures/periodic-single-flops-fails.svg). Chronos-2 trains on nothing, so it has no place there._

![Prospective risk against cumulative training FLOPs, for the arms that end significantly below chance](figures/periodic-single-flops.svg)

_**Figure 3.** DeepAR's curve sits about six orders of magnitude to the right of Pro-MLP's. Prospective risk against cumulative training FLOPs, for the arms of Figure 1. Lines as in Figure 1._

**Result.** Pro-MLP drops near the Bayes risk in one checkpoint and stays there, apart from a late spike on one seed. Pro-OMLP falls gradually to meet it. Pro-Forest falls early but rebounds on one seed, and Pro-OForest falls slowly and ends well above the MLPs. DeepAR leaves chance later and falls unevenly. One seed returns to chance late in the run, and DeepAR ends above Pro-MLP. Chronos-2 stays at chance, as MLP, OMLP, Forest and OForest do.

These runs do not show why DeepAR learns the switching slowly or why Chronos-2 does not learn it. Each reads the labels as a series with $x$ as a covariate. The label flips with $x$, so the series alone looks like noise. A forecaster has to read the label through $x$ and the phase of the task together.
