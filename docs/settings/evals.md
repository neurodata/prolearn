(evals)=
# Evals

An eval scores an agent on a stream. Every result page uses the same eval, prospective risk.

At each checkpoint $t \in \mathcal C \subseteq \lbrace 0, \ldots, T \rbrace$ the agent stops, with the parameters $\theta_{t} \in \Theta$ it learned from the samples through step $t$. It then predicts $K \in \mathbb Z_{>0}$ futures, each of which continues the stream from step $t$ for $T_{\mathrm{h}} \in \mathbb Z_{>0}$ steps. Future $k$ holds an input $x_{t+\Delta}^{(k)} \in \mathcal X$ and its label $y_{t+\Delta}^{(k)} \in \mathcal Y$ at each offset $\Delta = 1, \ldots, T_{\mathrm{h}}$. The agent's predictive distribution is $p : \Phi \times \mathcal X \times \Theta \to \mathcal P(\mathcal Y)$, and $\phi : \mathbb Z_{>0} \to \Phi$ gives the time features. Prospective risk is the agent's error on the futures, with offset weights $w_{\Delta} \in [0, 1]$ that sum to 1:

$$
\begin{array}{ll}
\hat y_{t+\Delta}^{(k)} = \arg\max_{y} p\left(y \mid \phi(t+\Delta), x_{t+\Delta}^{(k)}; \theta_{t}\right) & \in \mathcal Y \\
\hat R_{t} = \frac{1}{K} \sum_{k=1}^{K} \sum_{\Delta=1}^{T_{\mathrm{h}}} w_{\Delta} \, \mathbf{1}\left\lbrace \hat y_{t+\Delta}^{(k)} \ne y_{t+\Delta}^{(k)} \right\rbrace & \in [0, 1]
\end{array}
$$

Every result page takes uniform weights, $w_{\Delta} = 1/T_{\mathrm{h}}$, and $K = 100$ futures. Checkpoint 0 scores $\theta_{0}$, before any data. An agent that guesses scores chance, 0.5. One that knows the rule at every step scores the Bayes risk, which is 0 in every classification setting here but periodic drift and block parity.

One of the $K$ futures from checkpoint $t$ is the stream itself, its steps $t + 1$ to $t + T_{\mathrm{h}}$. The other $K - 1$ are drawn fresh from step $t$ on. So each seed draws one stream of $T + T_{\mathrm{h}}$ steps, the agent trains on its first $T$, and every agent sees the same stream, so arms pair by seed. A step with several samples scores the share of them predicted wrongly. A future step with no samples is left out, and the weights of the rest are renormalized.

{func}`prolearn.model_selection.evaluate_over_time` runs the agent along the stream and computes $\hat R_{t}$ at each checkpoint.

(evals-regression)=
## Regression

With real-valued targets, $\mathcal Y = \mathbb R$, the squared error takes the place of the 0-1 loss. The agent's prediction is a number, $\hat y_{t+\Delta}^{(k)} \in \mathbb R$, and the rest of the eval is unchanged:

$$
\hat R_{t} = \frac{1}{K} \sum_{k=1}^{K} \sum_{\Delta=1}^{T_{\mathrm{h}}} w_{\Delta} \left( \hat y_{t+\Delta}^{(k)} - y_{t+\Delta}^{(k)} \right)^{2} \in [0, \infty)
$$

Chance is the risk of the best prediction that reads neither the input nor the step, which is the variance of the target. The Bayes risk is the variance of the noise.
