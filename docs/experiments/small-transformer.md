# A Transformer the size of the MLP

The default batch Transformer has about 100,000 weights. Pro-MLP, the [32, 32] MLP with harmonic time features, has 2,786. On the periodic task with one sample per step, Pro-TF reaches Pro-MLP's risk but trains with about 1,800 times its FLOPs. This page asks whether a Transformer with as many weights as Pro-MLP reaches its prospective risk, and at what training FLOPs (#180).

**Learners.** The small Transformer has `d_model` 16, 2 heads, one block, a feedforward of 32 and a context of 8 samples. Every other setting is that of the default batch Transformer. With harmonic features it has 2,946 weights, against Pro-MLP's 2,786. Without time it has 2,146, against MLP's 1,186. It runs as TF (small) without time, Pro-TF (small) with harmonic features and RoPE-TF (small) with rotary steps. On the periodic task, RoPE-TF (small, context 64) has the same sizes with the default context of 64. The figures set them beside MLP, Pro-MLP and the default TF, Pro-TF and RoPE-TF. The rest of each setting's arms are on its own page.

**Settings.** Two settings, 3 seeds each, with the evaluation of their own pages. The periodic task with one sample per step switches tasks every 10 steps, and scores $K = 100$ futures of $H = 200$ steps every 50 steps. Steep linear drift moves the boundary 0.4 per step, with 20 samples per step, and scores futures of $H = 50$ steps. The small arms ran from commit `c2f8f89` on Skipjack, on CPUs, and RoPE-TF (small, context 64) from `c39b41d`.

## Periodic task, one sample per step

![Prospective risk over time on the periodic task with one sample per step, for the small Transformers, the MLPs and the default Transformers](figures/periodic-single-small-tf-risk.svg)

_**Figure 1.** With harmonic features, the small Transformer reaches the Bayes risk, as Pro-TF and Pro-MLP do. Without time it stays at chance, and with rotary steps it stays near chance. With rotary steps and a context of 64, it leaves chance but does not settle. Prospective risk, the mean of 3 seeds in bold and each seed thin. Dotted: chance. Dashed: Bayes risk. Single seeds above 0.6 are cut off at the top._

![Prospective risk against cumulative training FLOPs on the periodic task with one sample per step](figures/periodic-single-small-tf-flops.svg)

_**Figure 2.** Pro-TF (small) spends 35 to 61 times Pro-MLP's training FLOPs to leave chance, and 60 to 270 times fewer than Pro-TF. Prospective risk against cumulative training FLOPs, for the arms of Figure 1. Lines as in Figure 1._

**Risk.** Over the last quarter of the run, Pro-TF (small) has risk 0.006, 0.018 and 0.002 on seeds 0 to 2. Pro-TF has 0.010, 0.008 and 0.012, and Pro-MLP 0.084, 0.026 and 0.006. Each seed shares one stream across the arms. On every seed, Pro-TF (small) ends below Pro-MLP. Against Pro-TF it is lower on two seeds and higher on one, so 3 seeds do not separate the two.

RoPE-TF (small) does not learn the task. Its last-quarter risk is 0.500, 0.404 and 0.474, while the default RoPE-TF reaches 0.006 on average. TF (small) stays at chance, as TF does. RoPE-TF (small) differs from RoPE-TF in its size and in its context, 8 samples against 64. With one sample per step, a context of 8 spans 8 steps, fewer than the 10 between switches. RoPE-TF (small, context 64) keeps the small size and restores the context of 64. Its last-quarter risk is 0.304, 0.284 and 0.224, below RoPE-TF (small) on every seed. So the short context accounts for part of the failure. The size accounts for the rest: at the same context, the small model stays far above RoPE-TF's 0.006. Its risk does not settle either. Each seed leaves chance by step 200 or 300, then swings between about 0.1 and 0.5 from checkpoint to checkpoint. These runs do not show why. By step 500 it has trained with 1.4e11 to 1.8e11 FLOPs, about 4 times RoPE-TF (small) and about a thirtieth of RoPE-TF.

**Cost.** Pro-TF (small) first drops below risk 0.1 at steps 300, 350 and 250, after 6.2e9, 1.1e10 and 5.6e9 training FLOPs. Pro-MLP gets there at step 250 on each seed, after 1.5e8 to 1.8e8 FLOPs. Pro-TF gets there at steps 350 to 400, after 6.9e11 to 1.7e12. Seed by seed, the small Transformer needs 60 to 270 times fewer FLOPs than Pro-TF, and 35 to 61 times more than Pro-MLP. A prediction costs about 6,400 FLOPs for Pro-TF (small), against 5,400 for Pro-MLP and 238,000 for Pro-TF.

## Steep linear drift

![Prospective risk over time on steep linear drift, for the small Transformers, the MLPs and the default Transformers](figures/linear-drift-steep-small-tf-risk.svg)

_**Figure 3.** The small Transformers track the default ones: TF (small) and RoPE-TF (small) end below chance, and Pro-TF (Fourier, small) stays at chance. Lines as in Figure 1. Pro-MLP (Fourier) and Pro-TF (Fourier) read harmonic features, as on the steep-drift page._

![Prospective risk against cumulative training FLOPs on steep linear drift](figures/linear-drift-steep-small-tf-flops.svg)

_**Figure 4.** The small Transformers reach the default ones' risk with hundreds of times fewer training FLOPs. Prospective risk against cumulative training FLOPs, for the arms of Figure 3. Lines as in Figure 1._

**Risk.** Over the last quarter, TF (small) averages 0.210 against TF's 0.204, and RoPE-TF (small) 0.194 against RoPE-TF's 0.166. Their seeds spread widely: RoPE-TF (small) has 0.040, 0.352 and 0.186. Pro-TF (Fourier, small) stays at chance, 0.488, as Pro-TF (Fourier) and Pro-MLP (Fourier) do. Harmonic features do not forecast the drift, as [the steep-drift page](linear-drift-steep.md) shows for the other learners.

**Cost.** TF (small) ends after 2.8e10 training FLOPs, against TF's 4.5e12. RoPE-TF (small) ends after 3.1e10, against RoPE-TF's 1.0e13. These are means over seeds at step 500.

## Result

On the periodic task, a Transformer with as many weights as Pro-MLP reaches its prospective risk when it reads harmonic features. It spends 35 to 61 times Pro-MLP's training FLOPs to get there, against about 1,800 times for the default Pro-TF. A prediction costs about 1.2 times Pro-MLP's FLOPs. Rotary steps carry over to the small model only in part. With a context of 8 it stays near chance, and with a context of 64 it ends near 0.27, against 0.006 for the default RoPE-TF. On steep drift, shrinking the Transformer leaves its risk about where it was, at under a hundredth of the training FLOPs. Matching Pro-MLP's weights does not match its training FLOPs, so weight count alone does not explain the gap. These runs do not show which part of the Transformer or its training costs the extra FLOPs.
