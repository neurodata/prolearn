# FLOPs of the adaptive random forest

{class}`prolearn.benchmarks.ARFClassifier` estimates the FLOPs of each call from what River 0.27.0's `forest.ARFClassifier` computes, at its default Hoeffding trees: the Gaussian splitter, adaptive naive Bayes leaves and ADWIN for warnings and drifts. Its notation is in the ARF FLOPs section of {doc}`the notation <index>`.

**Where the arithmetic runs.** River 0.27.0 runs each tree and each ADWIN in Rust. So the costs come from the Rust source in River's sdist, `rust_src/hoeffding_tree.rs`, `gaussian.rs`, `mean.rs`, `variance.rs` and `adwin.rs`. The Python side keeps the ensemble loop, the Poisson draws, the accuracy metric and the vote, in `river/forest/adaptive_random_forest.py`.

**Unit.** One FLOP is one floating-point add, subtract, multiply, divide, comparison, `exp`, `ln`, `log2`, `sqrt`, `erf`, `isnan` or `isfinite`. Integer work, indexing and Python's dict handling are not counted.

## Costs per operation

Each cost is read from the Rust or Python function named beside it.

| Cost | FLOPs | Source |
| --- | --- | --- |
| $c_{\mathrm{p}}$, one branch at predict | 2: `isnan` and the threshold comparison | `leaf_index` |
| $c_{\mathrm{l}}$, one branch at learn | 3: the same, and the branch's weight sum | `learning_leaf_index` |
| $c_{\mathrm{nb}}$, naive Bayes label | $C(5 + 15M)$: per class the prior's divide and `ln`, per feature 15 for `isnan`, the Gaussian log density and its sum | `naive_bayes_prediction` |
| $c_{\mathrm{nbp}}$, naive Bayes probabilities | $C(13 + 15M) + 3$: the total, per class the prior and the same sums, the maximum, two passes of `exp`, the normalizer, and the test of the adaptive tallies | `naive_bayes_proba`, `Leaf::predict_proba` |
| $c_{\mathrm{mc}}$, majority probabilities | $c_{\mathrm{mc}} = 2C$ | `majority_proba` |
| $c_{\mathrm{obs}}$, one Gaussian observer update | 18: `isnan`, the weight test, minimum, maximum, the weighted mean at 7 and variance at 7 | `GaussianObserver::update`, `update_weighted` |
| $c_{\mathrm{leaf}}$, one active leaf update | $c_{\mathrm{nb}} + 2C + 3 + 18M$. An inactive leaf adds only its count, at 1 | `Leaf::learn` |
| $c_{\mathrm{chk}}$, the grace test | $C + 2$ | `learn` |
| $c_{\mathrm{thr}}$, one candidate threshold | $c_{\mathrm{thr}} = 35C + 30$: the Gaussian CDF per class, the branch fractions, three entropies and the merit | `best_split_candidate`, `split_merit` |
| $c_{\mathrm{split}}$, one split check | $c_{\mathrm{split}} = 5C + 13 + M c_{\mathrm{feat}}$, with $c_{\mathrm{feat}} = 5C + 5 + B c_{\mathrm{thr}}$, plus sorting the $M + 1$ merits. The leaf's total is taken three times, the third to reset a failed check | `attempt_split`, `best_split_candidate`, `learn` |
| $c_{\mathrm{ins}}$, one ADWIN insert | 20, with the bucket merges amortized | `insert_element`, `compress_buckets` |
| $c_{\mathrm{cut}}$, one entry of an ADWIN scan | 31, with the cut test. No scan runs until the width passes ADWIN's grace period of 10 | `detect_change`, `evaluate_cut` |
| $c_{\mathrm{py}}$, Python per tree | $c_{\mathrm{py}} = 2 w_{n} + 7$: the accuracy update at 3, and the Poisson draw at $2 w_{n} + 4$ | `learn_one`, `utils.random.poisson` |

## Algorithm: learn

**Input:** a sample $\left(x, y\right)$, the forest after `partial_fit` learned it

**Output:** $F_{\mathrm{learn}}$, the estimated FLOPs of learning the sample

<!-- step: arf_flops.learn -->

1. **for** $n = 1, \ldots, N$ **do**
    1. **infer the tree's label:** add $c_{\mathrm{p}} L_{n}$ and $a_{n} c_{\mathrm{nb}} + (1 - a_{n}) C$ `# ARF predicts before it learns, for the accuracy and ADWIN`
    2. **update the metric and draw the weight:** add $c_{\mathrm{py}}$
    3. **if** $w_{n} > 0$ **then**
        1. **learn the tree:** add $c_{\mathrm{l}} L_{n} + 1$, $a_{n}(c_{\mathrm{leaf}} + c_{\mathrm{chk}})$ and $1 - a_{n}$ `# the Poisson weight scales the statistics, so the cost does not grow with it`
        2. **check the split:** add $a_{n} w_{n} c_{\mathrm{split}} / G$ `# a leaf checks after each G of weight, about G over lambda samples, not G samples`
        3. **learn the background tree:** if $b_{n} = 1$, add the same two terms with $\tilde L_{n}$ and $\tilde a_{n}$
        4. **update both ADWINs:** add twice $c_{\mathrm{ins}} + (J_{n} c_{\mathrm{cut}} + 1) / Q$, with $J_{n} = K \log_{2}(W_{n} / K)$
    4. **end if**
2. **end for**

A call with $R$ samples adds this for each sample. The wrapper reads each tree's weight seen before and after the call, so it knows the sum of the $R$ weights, not each one. With $R = 1$ it knows whether $w_{n} > 0$. With more, each tree takes the ADWIN and learn terms an expected $R(1 - e^{-\lambda})$ times, at most its weight. A tree's replacement after drift copies references and adds no FLOPs. A tree replaced during the call, by drift or by a new warning, counts its learning before the replacement from its own weight and snapshot, and each tree in a slot takes the slot's updates in proportion to its weight. A tree predicts the sample before it learns it, so a tree that had learned nothing before a one-sample call adds no label.

## Algorithm: predict

**Input:** a query $x$, the forest

**Output:** $F_{\mathrm{predict}}$, the estimated FLOPs of predicting $x$

<!-- step: arf_flops.predict -->

1. **for** $n = 1, \ldots, N$ **do**
    1. **infer the tree's probabilities:** add $c_{\mathrm{p}} L_{n}$ and $a_{n} c_{\mathrm{nbp}} + (1 - a_{n}) c_{\mathrm{mc}}$
    2. **weight by accuracy:** add $c_{\mathrm{vote}} = 2C + 2$ `# the accuracy, the test that it is positive, the product and the sum`
2. **end for**
3. **normalize:** add $c_{\mathrm{mc}}$ in River's vote and again in prolearn's wrapper

Background trees take no part in prediction. A tree that has learned nothing returns no probabilities, so it adds only its accuracy weight, at 2. When no tree has learned, River's vote has nothing to normalize. River builds the forest on the first sample it predicts and gives that sample no vote.

## What is exact and what is estimated

The weights $w_{n}$, the background trees $b_{n}$ and the ADWIN widths $W_{n}$ are read exactly from the forest. The path length and the leaf's activity are averages over each tree's leaves, weighted by their counts, from a node snapshot read after the call. Every active leaf is counted as predicting by naive Bayes, an upper bound, since River hides the tallies that choose the mode. The count of split checks and ADWIN's bucket entries are estimates. Each $c$ above is a hand count of the source, with an error of a few FLOPs.

**Code.** `prolearn._arf_flops` holds the costs and the count, and {class}`prolearn.benchmarks.ARFClassifier` sets `flops_` after each `partial_fit` and `predict_proba`, labeled estimated. The comments `# step: arf_flops.learn` and `# step: arf_flops.predict` mark the steps. A test pins River 0.27.0 and the private attributes the count reads.
