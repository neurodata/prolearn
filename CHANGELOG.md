# Changelog

Each pull request adds its user-facing changes under "Unreleased".

## Unreleased

### Changed

- The docs gallery's example on made-up risks is replaced by one that reads the committed result file of the Experiments page on Poisson sampling and draws that page's first figure, with the same code. The gallery figure changes whenever the page's does.
- `TorchMLPClassifier.partial_fit_steps_` counts optimizer steps under `early_stopping` too. Before, it counted epochs there and optimizer steps otherwise, and the two differ when the buffer holds more than `batch_size` samples. The learner page and docstrings now say that only the batch MLP stops by patience. The boosted trees and `partial_fit` search every iteration, and `partial_fit` searches epochs, not optimizer steps.
- Figures mark the model by color and the mode by line style. `FAMILY_COLORS` gives a batch family and its online counterpart one color: MLPs blue, trees red, Transformers green, CNNs pink. The new `MODE_STYLES` draws batch dashed and online solid, and the new `TIME_MARKERS` marks the time features on each mean curve: none for harmonic features, crosses without time, circles for rotary steps, squares for polynomial features. They replace `LINE_STYLES`. The legend gives each model a column, with rows aligned across columns, batch above online.
- The flipping task's figures split in two: the arms with time features or rotary steps, shown on its page, and the arms without, linked from it. The tree arms are renamed: GBT and Pro-GBT become Forest and Pro-Forest, and ARF and Pro-ARF become OForest and Pro-OForest, in the result file too.
- The flipping task's Transformers with rotary attention on steps are now RoPE-TF and RoPE-OTF, drawn dotted. Pro-TF and Pro-OTF are new arms that add the harmonic time features to each token, as Pro-MLP does, with rotary attention on token places, built by `TorchTransformerClassifier(positions="index", time_features=SinusoidalTimeFeatures())`.
- In online mode, `evaluate_over_time` makes no update at a step with no samples. Before, it called `partial_fit` again on the unchanged buffer, so ARF learned its latest sample again at each such step. The learner page says so in a note under the algorithm. On the Poisson setting of the flipping task, OMLP, Pro-OMLP, ARF and Pro-ARF are rerun and the figures redrawn.
- `TorchTransformerClassifier.fit` now draws each (context end, query) pair with probability proportional to its weight in the batch loss on the Transformer page. A context end that reaches few offsets no longer counts as much as one that reaches all of them, every sample at a step can be a query, and a step with no samples can end a context. Seeded fits give different weights than before.
- In batch mode, `evaluate_over_time` passes each step's new samples between checkpoints to a learner with `update_context`, which takes them into the context it predicts from, with no change to its parameters or input scaler. `TorchTransformerClassifier.update_context` does this, so the batch Transformer's predictions read its latest samples between refits, as its Algorithms page states. Its cost is recorded under perceive. Prospective risk, scored right after each refit, is unchanged. Instantaneous risk at a checkpoint now reads the samples since the last refit.
- `prolearn.ensemble.HistGradientBoostingClassifier(early_stopping=...)` takes `False`, `"prospective"` or `"classical"`, with `True` meaning `"prospective"`. Under `"classical"`, `fit` holds out random whole steps, chooses the tree count with the least held-out loss, and keeps those trees of the fit on the rest, with no refit. The flipping task's GBT stops early by the classical rule, and Pro-GBT by the prospective rule. GBT's runs and the figures are redone.
- The flipping task's online MLPs, OMLP and Pro-OMLP, now train with AdaGrad at 0.1 in place of SGD with a decaying step size. Their runs and figures are redone, and the online Algorithms page writes out AdaGrad's step.
- `TorchMLPClassifier(early_stopping=...)` takes `False`, `"prospective"` or `"classical"`, with `True` meaning `"prospective"`. Under `"classical"`, `fit` holds out random whole steps and keeps the weights of the epoch with the least held-out loss, as scikit-learn's `MLPClassifier` does. `partial_fit` now stops early too: it searches all `max_partial_fit_steps` epochs on the samples it keeps, and takes the epoch count with the least held-out loss on every sample. The flipping task's MLP and OMLP stop early by the classical rule, and Pro-MLP and Pro-OMLP by the prospective rule. Their runs and figures are redone.
- The tree families plot in reds: batch GBT vermilion, `#D55E00`, and ARF a lighter red, `#EE6677`, as the MLPs are dark and light blue.
- A figure's legend gives each method family its own column, so adding an arm to a setting adds a column instead of wrapping into another family's row. Within a column, the arm with time features sits above the arm without, and further variants follow. The chance and Bayes-optimal levels share a last column. The figures on the Experiments pages are redrawn from their result files.
- The docs gallery saves its figures as SVG through `prolearn.plotting.save_svg`, with the fonts embedded, in place of PNG. An example with figures takes its first SVG as its thumbnail.
- Figures are drawn for a dark page, with an opaque near-black background and light ink, and set in New Computer Modern: the body face for labels, ticks and legends, the sans for panel titles. The two OpenType faces ship in the package under their GUST Font License. `prolearn.plotting.save_svg` embeds a subset of each face a figure uses, so the SVG renders the same anywhere. Text stays text.
- The Experiments page on Poisson sampling for the flipping task draws its two figures in the dark style, from the same result files.
- The docs are set in New Computer Modern, body text in the serif and headings in the sans, with a light and a dark color scheme. Links in running text have a thin, faint underline. Navigation links have none until hovered. Names of functions, classes, parameters and types are in monospace everywhere, page titles and parameter lists included.
- The docs gallery example draws risk over time and against FLOPs, with no paired-difference figure.
- The API reference has a page per module and per public object, so the docs' left sidebar navigates it.
- A result file holds every run on one setting, all arms and seeds: `schema_version` 2, with `setting`, `reference`, `resources` and a `runs` list. `prolearn.plotting.plot_risk` and `plot_paired_differences` take that one file. Files store no summaries over seeds.
- `AGENTS.md` allows reusing code from earlier prospective-learning repos.
- Result files may have a checkpoint at `t = 0`, which scores a learner before any data.
- Plots draw the mean over seeds, with a band for the mean's 95% interval from 10 seeds and each seed as a thin line below 10. Time is on a linear axis. A log axis, for FLOPs or joules, draws 0 left of an axis break.
- A log axis labels every decade, with SI prefixes such as 1k, 10k and 1M, and m or µ below 1. The unit stays in the axis title.
- Every results figure is 7.2 inches wide, with a legend of up to 3 columns, and the risk axis is ticked at the chance and Bayes levels.

### Added

- `experiments/run_optimizers.py` runs Pro-MLP and Pro-OMLP on `periodic-poisson` under three optimizers and rates each, on seeds 3 to 62, in parallel worker processes, with an optional progress writer, as `run_periodic.py` takes. `experiments/draw_optimizers.py` reports each arm's paired difference from its learner's default with simultaneous 95% intervals, and draws risk over time per arm. On 60 seeds, no arm lowers mean prospective risk below its default, AdaGrad at 0.1 stays for Pro-OMLP. SGD at 0.3 ties SGD at 0.1 for Pro-MLP at 0.44 of its training FLOPs, so the batch MLPs, MLP and Pro-MLP, now train at 0.3. Their runs on the flipping task are redone, and the earlier result file is kept under `docs/experiments/archive/`.
- `TorchMLPClassifier` and `prolearn.ensemble.HistGradientBoostingClassifier` take `refit`, after scikit-learn's `GridSearchCV(refit=True)`, which sets how an early-stopped `fit` finishes apart from which steps it holds out. `True` refits the chosen number of epochs or trees on every sample, and `False` keeps the best fit without the held-out steps. The default is `True`, so the classical rule now refits too, and the flipping task's MLP and GBT runs are redone. `partial_fit` ignores it.
- `TorchMLPClassifier(solver=...)` takes `"sgd"`, `"adamw"` or `"adagrad"`, as scikit-learn's `MLPClassifier` names its solvers, with `"sgd"` the default. AdamW's settings take scikit-learn's names `beta_1`, `beta_2` and `epsilon`. The adaptive solvers step at the constant `learning_rate_init` and ignore the SGD schedule and momentum. `weight_decay` applies to every solver.
- `prolearn.nn.TorchTransformerClassifier`, a Transformer that predicts each query's label from a context of its latest training samples, with `fit`, `partial_fit` and `predict` over arrays and steps. Rotary attention reads each sample's step, so a query sees its offset to every context sample. Training pairs a context with a later sample as its query, at an offset drawn from the evaluation's weights. Its batch and online arms, with rotary steps and with token order alone, run on the flipping task. The Algorithms section gains its page, and the palette gives the Transformers greens.
- `prolearn.benchmarks.ARFClassifier` wraps River's adaptive random forest, learning each sample once, with time features as the other learners take them. River installs with the new `benchmarks` extra. The page for the 20-step flipping task runs ARF and Pro-ARF beside the MLPs and the batch trees.
- The Experiments page for the 20-step flipping task runs the batch gradient-boosted trees, with and without time, beside the MLPs. `experiments/run_periodic.py --arms` runs only the named arms and appends their runs to the setting's result file, and each run records the git commit it ran at. A result file's runs may then come from different commits.
- `samples_per_step` on `prolearn.datasets.make_bernoulli` and `make_periodic` sets the number of samples at each step. An int fixes the count. A frozen discrete distribution from `scipy.stats`, such as `poisson(1)`, draws the count afresh at each step, so a step may have none. Futures are drawn the same way. An Experiments page runs the batch and online MLP and the batch gradient-boosted trees, with and without time, on the flipping task with a period of 10 and Poisson(1) samples per step, as in Fig. 2 of Bai et al. (AGI 2025).
- `prolearn.datasets.make_periodic`, which draws a stream whose label is the sign of $x$, flipped in every second block of `period` steps. It also draws the futures that continue the stream from chosen checkpoints. Its Experiments page runs the batch and online MLP on it, with and without time features.
- `instantaneous` on `prolearn.plotting.plot_risk`. With `False`, risk over time is drawn as one panel of prospective risk.
- `prolearn.ensemble.HistGradientBoostingClassifier`, scikit-learn's histogram gradient-boosted trees with time features beside the inputs, for batch mode. With `early_stopping=True`, `fit` chooses the number of boosting iterations by prospective risk on the latest steps, then refits on every sample. It counts its own FLOPs: prediction from each tree's expected path length, or exactly with `flops="exact"`, and fitting estimated from the fitted trees.
- `status` on `prolearn.resources.ResourceMeter.add_flops`, so an exact count can be labeled measured, and FLOPs added right after a call, which go to that call without adding to its time.
- `scikit-learn` as a dependency.
- scikit-learn's `learning_rate` schedules on `prolearn.nn.TorchMLPClassifier`, `"constant"` and `"invscaling"`, with `learning_rate_init`, `power_t` and a floor, `learning_rate_min`. The online binary-stream learners use `invscaling` from 0.3, floored at 0.01.
- `fit` on `prolearn.nn.TorchMLPClassifier` and `prolearn.prospective.ProspectiveClassifier`, which trains from new weights until the training loss stops falling, with scikit-learn's `max_iter`, `tol` and `n_iter_no_change`.
- Batch mode in `prolearn.model_selection.evaluate_over_time`, which refits from scratch on every sample at each checkpoint and records the epochs of each fit, and its Algorithms page.
- `prolearn.datasets.make_bernoulli`, which draws a stream of binary labels, IID or alternating with the step's parity, and the futures that continue it from chosen checkpoints.
- `prolearn.preprocessing.SinusoidalTimeFeatures`, harmonic sines and cosines of the step, and `prolearn.weights.UniformWeights`.
- `prolearn.prospective.ProspectiveClassifier`, which adds time features to a classifier's inputs, and `prolearn.nn.TorchMLPClassifier`, an MLP with online SGD updates.
- `prolearn.model_selection.evaluate_over_time`, which runs a learner online through a stream and records its prospective and instantaneous risk and the meter's readings at each checkpoint.
- Algorithms and Experiments sections in the docs, with result files and figures for the batch and online MLP, with and without time features, on IID and alternating binary labels.
- `numpy` as a dependency.
- `prolearn.plotting`, which draws risk over time, prospective risk against cumulative training FLOPs or joules, and paired per-seed differences from result files. It fixes one color per method family, marks time features by line style, draws chance and Bayes-optimal levels, and saves SVG. `prolearn[plot]` installs matplotlib for it.

### Removed

- The flipping task's 20-step setting, with one sample per step: its Experiments page, result file, figures, and its entry in `experiments/run_periodic.py`. The task runs on one setting, with a period of 10 and a Poisson(1) number of samples per step, for 500 steps. The Experiments index describes that setting's evaluation, and its page describes the task.
- The Experiments pages, result files and scripts for the IID and alternating binary label streams. The periodic task covers the same learners. `prolearn.datasets.make_bernoulli` stays.

### Fixed

- `prolearn.datasets.make_bernoulli` checks checkpoints' range before their order, so unsigned checkpoints cannot wrap past the check. It raises on bad future arguments before drawing from a given generator.

## 0.1.0.dev0 (2026-11-29)

### Added

- `prolearn.resources.ResourceMeter`, which records the time, FLOPs, energy, memory and updates of each call a learner makes, as readings labeled measured, estimated or absent. Its `resources()` block also records the energy source, idle power and any other load on the machine.
- `prolearn.results`, which validates result files against a JSON Schema shipped with the package, and saves and loads them.
- `jsonschema` as a dependency, `prolearn[torch]` for torch FLOP counts and device memory, and `prolearn[energy]`, which reads energy counters through Zeus.
- Package skeleton, tooling, CI, Sphinx documentation site with an examples gallery and release workflow.
