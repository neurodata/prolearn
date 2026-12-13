(evals)=
# Evals

An eval scores a learner on a stream. Every result page uses the same eval, prospective risk.

At each checkpoint $t \in \mathcal C$ the learner stops, with the parameters $\theta_{t}$ it learned from the samples through step $t$. It then predicts $K$ futures, each of which continues the stream from step $t$ for $H$ steps. Future $k$ holds $x_{t+\Delta}^{(k)}$ and $y_{t+\Delta}^{(k)}$ at each offset $\Delta = 1, \ldots, H$. Prospective risk is the learner's error on the futures, with offset weights $w_{\Delta}$ that sum to 1:

$$
\hat R_{t} = \frac{1}{K} \sum_{k=1}^{K} \sum_{\Delta=1}^{H} w_{\Delta} \, \mathbf{1}\left\lbrace \hat y_{t+\Delta}^{(k)} \ne y_{t+\Delta}^{(k)} \right\rbrace, \qquad \hat y_{t+\Delta}^{(k)} = \arg\max_{y} f\left(y \mid \phi(t+\Delta), x_{t+\Delta}^{(k)}; \theta_{t}\right)
$$

Every result page takes uniform weights, $w_{\Delta} = 1/H$, and $K = 100$ futures. Checkpoint 0 scores $\theta_{0}$, before any data. A learner that guesses scores chance, 0.5. One that knows the rule at every step scores the Bayes risk, which is 0 in every setting here but periodic drift, XOR Trunk and block parity.

One of the $K$ futures from checkpoint $t$ is the stream itself, its steps $t + 1$ to $t + H$. The other $K - 1$ are drawn fresh from step $t$ on. So each seed draws one stream of $T + H$ steps, the learner trains on its first $T$, and every learner sees the same stream, so arms pair by seed. A step with several samples scores the share of them predicted wrongly. A future step with no samples is left out, and the weights of the rest are renormalized.

{func}`prolearn.model_selection.evaluate_over_time` runs the learner along the stream and computes $\hat R_{t}$ at each checkpoint.
