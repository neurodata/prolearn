(evals)=
# Evals

An eval scores a learner on an experiment's stream. Every result page uses the same eval, prospective risk.

At each checkpoint, the learner stops and predicts the future. Prospective risk is the share of its predictions that are wrong over the next $H$ steps, weighted uniformly over the steps and averaged over $K = 100$ futures that continue the stream from that checkpoint. A learner that guesses scores chance, 0.5, and one that knows the rule at every step scores the Bayes risk, 0 in every setting here but periodic drift, XOR Trunk and block parity. [Evaluating a learner](../algorithms/evaluate.md) gives the algorithm, and {func}`prolearn.model_selection.evaluate_over_time` computes it. Each seed draws one stream, shared by every learner, so arms pair by seed.
