# P3.1: When does a distribution model beat a mean model for policy gradients? (LAT-40)

Script: `scripts/p3_1_toy_distributional.py` (CPU, 9 min; `--smoke` in under 1 min).
Raw numbers: `outputs/p3_1/results.json`, log: `outputs/p3_1/run.log`.

P3.0 found that, with a quadratic reward and one step, the MSE-trained MLP (the
conditional mean $\mathbb E[x \mid a]$) gave better smoothed gradients than diffusion. This
follow-up tests the three cases where a model of the outcome distribution should matter:
a reward that is strongly nonlinear in the outcome, an event reward, and multi-step
rollouts. Data regimes B (hidden physics) and C (unrecorded action noise) from P3.0, 3 seeds.

## Setup

**Estimators** are the same as in P3.0. *Reference*: gradient of the true expected reward,
by central differences on the true sim with common random numbers. *Sim exact*: autograd
through the true sim, averaged over the same noise. *MLP*: autograd through the MSE model.
*Diffusion*: autograd through DDIM (20 steps) with fixed noise, averaged over K samples.

**Models.** One-step experiments (1, 2) reuse P3.0's data, models, hyperparameters and
seeds unchanged (50k samples, MLP 4k steps, DDPM 8k steps, K = 512). The multi-step models
use the same classes with 3 inputs and 2 outputs, 100k transitions, MLP 8k steps, DDPM 16k
steps (P3.0's 1:2 ratio), K = 256. Nothing was tuned for either model. Before the run I
only scanned the true sim (no models) to choose the target and the initial state below.

**1. Nonlinear reward.** Ball over the wall (P3.0), reward
$r = \exp(-(x - x^*)^2 / 2s^2)$ with $s = 0.2$. Two targets: $x^* = 2.4$ (P3.0's target,
best at $a = 4.0$) and $x^* = 2.0$, just beyond the jump (best at $a = 3.45$). At
$x^* = 2.4$ the reward at the jump ($x = 1.88$) is only 0.03, so the jump barely matters.
At $x^* = 2.0$ the band overlaps the jump, so the trade-off between clearing the wall and
hitting the band matters. Gradient ascent starts at $a = 3.0$ (150 steps, lr 0.05).

**2. Event reward.** $r = \mathbb 1[x > x_{wall}]$ (cleared the wall). Reference:
$\partial_a P(\text{clear} \mid a)$ under the regime noise. Models use the surrogate
$r_\tau = \sigma((x - x_{wall})/\tau)$, $\tau \in \{0.1, 0.3\}$ (the outcome jumps from 0.3
to 1.88). The surrogate changes the objective, so the main metric is the correlation of
the gradient curve with the reference. Sign is scored where $|\text{ref}| > 5\%$ of its max.

**3. Multi-step.** A ball on a floor, $dt = 0.05$, state $(y, v)$, semi-implicit Euler.
Each step a push $u_t = \theta$ is added to the velocity; below the floor the ball is
reflected with restitution 0.8. Start $y_0 = 0.3$, $v_0 = -2$ (thrown down). Reward per
step $\exp(-(y - 0.3)^2 / 2 \cdot 0.1^2)$, a narrow height band; return
$J_H = \sum_{t \le H} r_t$, $H \in \{1, 4, 16\}$, $\theta \in [0, 0.6]$ (31 points).
Regime B: floor height $\sim \mathcal N(0, 0.05^2)$ per episode, not observed. Regime C:
$u_t = \theta + w_t$, $w_t \sim \mathcal N(0, 0.1^2)$ per step, the model sees $\theta$.
One-step models map $(y, v, u) \to (\Delta y, \Delta v)$; they are trained on random
transitions (velocity in $[-4.5, 4.5]$, push in $[-0.3, 0.9]$, half of the states within
0.3 m of the floor so contact is not rare) and rolled out autoregressively.

Contact in this toy (checked in the log): the first contact moves from step 3 to step 4
at $\theta \approx 0.49$, and a second bounce leaves the 16-step window at
$\theta \approx 0.11$. The step map is continuous in $y$ but $v$ jumps to $-0.8v$, so $J_4$
and $J_{16}$ jump in $\theta$. $J_1$ has no contact in this range; $H = 1$ is a smooth
control.

Design choices that differ from the brief, and why:
- Regime B uses floor-height noise, not restitution noise. Restitution noise does not move
  the first-contact time, so the expected return would keep its jumps and the reference
  gradient would not exist.
- The start height is 0.3 m, not near the floor, so that a random floor never lies above
  the ball at the start.
- No action clipping: the data covers $\theta \pm 3\sigma$, and clipping would only add flat regions.
- The models predict the change in state, not the next state (same for both models).

**Metrics** (mean ± std over 3 seeds): sign agreement, relative error
$\overline{|g - \text{ref}|} / \overline{|\text{ref}|}$, and Pearson correlation of the
gradient curve with the reference. For the multi-step case also: value error of the
model's $J_H$ against the true $\mathbb E[J_H]$, seed std (std of the gradient across the 3
seeds, averaged over $\theta$, divided by $\overline{|\text{ref}|}$), and per-sample std
(std of the per-sample pathwise gradients, divided by $\overline{|\text{ref}|}$). Sim exact
uses one fixed noise set, so its ± is 0.

**Sanity checks** (log): the sim jumps from $x = 0.30$ at $a = 3.12$ to $x = 1.88$ at
$a = 3.14$. The multi-step reference, recomputed with a second noise seed, differs by a
relative error of at most 0.009. Final training losses (normalized MSE for the MLP,
eps-MSE for the DDPM): one-step MLP 0.13–0.17, DDPM 0.06–0.08 (B) and 0.24–0.28 (C);
multi-step MLP 0.08–0.13 (B) and 0.011–0.022 (C), DDPM 0.045–0.053.

## Results

### 1. Nonlinear reward

![P3.1 one-step](figures/p3_1_one_step.png)

| Regime | Target | Estimator | Sign near jump | Sign all | Rel. error | Corr. | Ascent from 3.0 ends at |
|---|---|---|---|---|---|---|---|
| B | 2.0 (best 3.45) | sim exact | 0.88 | 0.92 | 0.42 | 0.92 | 3.33 |
| B | 2.0 | MLP | 0.88 ± 0.00 | 0.74 ± 0.01 | 1.50 ± 0.01 | 0.21 ± 0.01 | 3.00, 3.00, 3.00 |
| B | 2.0 | diffusion | 0.94 ± 0.05 | **0.95 ± 0.02** | **0.34 ± 0.07** | 0.91 ± 0.04 | 3.44, 3.36, 3.46 |
| B | 2.4 (best 4.00) | sim exact | 1.00 | 0.94 | **0.08** | 1.00 | 4.00 |
| B | 2.4 | MLP | 1.00 ± 0.00 | 0.81 ± 0.00 | 0.52 ± 0.01 | 0.86 ± 0.00 | 3.00, 3.00, 3.00 |
| B | 2.4 | diffusion | 1.00 ± 0.00 | 0.97 ± 0.01 | 0.12 ± 0.07 | 0.96 ± 0.06 | 4.00, 4.00, 4.00 |
| C | 2.0 (best 3.45) | sim exact | 0.56 | 0.87 | 0.66 | 0.77 | 3.07 |
| C | 2.0 | MLP | 0.88 ± 0.00 | 0.81 ± 0.00 | 1.59 ± 0.00 | 0.43 ± 0.01 | 3.00, 3.00, 3.00 |
| C | 2.0 | diffusion | 0.94 ± 0.05 | **0.98 ± 0.02** | **0.54 ± 0.04** | 0.85 ± 0.02 | 3.37, 3.25, 3.40 |
| C | 2.4 (best 4.00) | sim exact | 1.00 | 1.00 | **0.03** | 1.00 | 3.99 |
| C | 2.4 | MLP | 1.00 ± 0.00 | 0.83 ± 0.00 | 0.96 ± 0.01 | 0.84 ± 0.00 | 3.00, 3.00, 3.00 |
| C | 2.4 | diffusion | 1.00 ± 0.00 | 0.94 ± 0.01 | 0.38 ± 0.03 | 0.94 ± 0.00 | 4.14, 4.13, 4.16 |

Reference ascent ends at 3.43 (B, 2.0), 4.01 (B, 2.4), 3.44 (C, 2.0), 4.00 (C, 2.4).

### 2. Event reward

The pathwise gradient of the indicator is zero. Autograd has no path through
$\mathbb 1[x > x_{wall}]$. Checked numerically with a per-sample finite difference
($\pm 10^{-4}$, fixed noise): MLP 0 of 53 actions nonzero in every seed; diffusion at most
3 of 27,136 (action, sample) pairs nonzero (samples sitting within $10^{-4}$ of the
threshold). This holds for any model, so the event reward needs a surrogate.

| Regime | $\tau$ | Estimator | Sign (support) | Rel. error | Corr. |
|---|---|---|---|---|---|
| B | 0.1 | sim exact | 0.31 | 1.08 | 0.29 |
| B | 0.1 | MLP | 0.91 ± 0.00 | 1.13 ± 0.02 | 0.71 ± 0.01 |
| B | 0.1 | diffusion | 0.85 ± 0.12 | 0.96 ± 0.07 | 0.41 ± 0.06 |
| B | 0.3 | sim exact | 0.59 | 1.17 | 0.14 |
| B | 0.3 | MLP | 0.91 ± 0.00 | **0.49 ± 0.02** | **0.93 ± 0.01** |
| B | 0.3 | diffusion | 1.00 ± 0.00 | 0.69 ± 0.12 | 0.56 ± 0.14 |
| C | 0.1 | sim exact | 0.00 | 1.12 | 0.21 |
| C | 0.1 | MLP | 0.90 ± 0.00 | 1.10 ± 0.00 | 0.66 ± 0.00 |
| C | 0.1 | diffusion | 1.00 ± 0.00 | 0.57 ± 0.04 | 0.69 ± 0.06 |
| C | 0.3 | sim exact | 0.38 | 1.19 | −0.02 |
| C | 0.3 | MLP | 0.90 ± 0.00 | **0.44 ± 0.00** | **0.93 ± 0.00** |
| C | 0.3 | diffusion | 1.00 ± 0.00 | 0.57 ± 0.06 | 0.79 ± 0.04 |

### 3. Multi-step rollouts

![P3.1 multi-step](figures/p3_1_multi_step.png)

(Curves are seed 0; the y-axis is clipped at 3× the largest reference value.)

| Regime | H | Estimator | Sign | Rel. error | Corr. | Value error | Seed std | Per-sample std |
|---|---|---|---|---|---|---|---|---|
| B | 1 | sim exact | 1.00 | 0.00 | 1.00 | – | – | 0.02 |
| B | 1 | MLP | 1.00 ± 0.00 | 0.02 ± 0.01 | 0.72 ± 0.34 | 0.01 ± 0.00 | 0.02 | – |
| B | 1 | diffusion | 1.00 ± 0.00 | 0.04 ± 0.02 | 0.31 ± 0.22 | 0.02 ± 0.00 | 0.04 | 0.51 ± 0.23 |
| B | 4 | sim exact | 1.00 | 0.32 | 0.96 | – | – | 1.29 |
| B | 4 | MLP | **0.10 ± 0.00** | 1.82 ± 0.01 | 0.49 ± 0.04 | 0.38 ± 0.00 | 0.03 | – |
| B | 4 | diffusion | 0.71 ± 0.08 | 1.20 ± 0.16 | 0.14 ± 0.17 | 0.18 ± 0.03 | 1.04 | 15.74 ± 2.90 |
| B | 16 | sim exact | 0.87 | 0.43 | 0.90 | – | – | 0.94 |
| B | 16 | MLP | 0.52 ± 0.00 | 1.66 ± 0.03 | 0.26 ± 0.02 | 0.74 ± 0.01 | 0.25 | – |
| B | 16 | diffusion | 0.59 ± 0.08 | 2.39 ± 1.00 | 0.28 ± 0.10 | **0.03 ± 0.00** | 2.49 | 38.43 ± 11.97 |
| C | 1 | sim exact | 1.00 | 0.00 | 1.00 | – | – | 0.01 |
| C | 1 | MLP | 1.00 ± 0.00 | 0.01 ± 0.01 | 0.98 ± 0.02 | 0.00 ± 0.00 | 0.01 | – |
| C | 1 | diffusion | 1.00 ± 0.00 | 0.04 ± 0.00 | 1.00 ± 0.00 | 0.03 ± 0.00 | 0.00 | 0.01 ± 0.00 |
| C | 4 | sim exact | 1.00 | 0.02 | 1.00 | – | – | 0.31 |
| C | 4 | MLP | 1.00 ± 0.00 | 0.61 ± 0.04 | 0.84 ± 0.00 | 0.03 ± 0.00 | 0.09 | – |
| C | 4 | diffusion | 0.89 ± 0.02 | 0.39 ± 0.00 | 0.99 ± 0.00 | 0.08 ± 0.00 | 0.08 | 1.57 ± 0.07 |
| C | 16 | sim exact | 0.90 | 0.19 | 0.97 | – | – | 1.66 |
| C | 16 | MLP | 0.71 ± 0.03 | 7.43 ± 0.96 | 0.01 ± 0.03 | 0.12 ± 0.01 | 2.56 | – |
| C | 16 | diffusion | 0.70 ± 0.03 | **1.53 ± 0.15** | **0.53 ± 0.06** | 0.13 ± 0.00 | 1.27 | 26.77 ± 0.49 |

At $H = 1$ the reference is almost constant (0.29–0.30), so its correlation is not meaningful.

## Findings

1. **Nonlinear reward: diffusion beats the mean model.** With the narrow band, diffusion's
   relative error is 0.12–0.54 against the MLP's 0.52–1.59, in both regimes and both targets.
   The MLP computes $r(\mathbb E[x])$. For $a < 3.3$ the mean outcome is far from the band,
   so its gradient is zero, and gradient ascent from $a = 3.0$ never moves (12 of 12 runs
   end at 3.00). Diffusion ascent ends at 3.25–3.46 (best 3.45) and 4.00–4.16 (best 4.00).
   This is the case P3.0 predicted: $\mathbb E[r(x)] \ne r(\mathbb E[x])$.
2. **But the exact sim is just as good when the jump hardly changes the reward.** For
   $x^* = 2.4$, sim exact has relative error 0.08 (B) and 0.03 (C), better than diffusion.
   Diffusion beats sim exact only for $x^* = 2.0$, where the band overlaps the jump
   (0.34 vs 0.42 in B, 0.54 vs 0.66 in C).
3. **Event reward: the mean model plus a broad surrogate is best.** The pathwise gradient
   of the indicator is zero through any model. With $\tau = 0.3$ the MLP's gradient curve
   correlates 0.93 with $\partial_a P(\text{clear})$ in both regimes; diffusion reaches
   0.56 (B) and 0.79 (C). My reading: here the outcome is bimodal, so the mean
   $\mathbb E[x \mid a]$ is close to an affine function of $P(\text{clear} \mid a)$, and a
   wide sigmoid of the mean tracks the probability. Diffusion's surrogate gradient comes
   only from the few samples near the threshold, which makes it spiky. Diffusion's own
   $P(\text{clear})$ curve is also shifted to lower $a$ than the true one (figure, column 3).
   With $\tau = 0.1$ both models are worse (correlation ≤ 0.71).
4. **Multi-step: the mean model fails as the horizon grows, diffusion fails less in C.**
   All estimators agree at $H = 1$ (relative error ≤ 0.04). In regime C (Markov action
   noise) the MLP rollout ignores how the noise spreads the trajectory. It reproduces the
   noise-free contact landscape, with a spike where the first contact moves from step 3 to
   4 ($\theta \approx 0.49$). At $H = 16$ its relative error is 7.43 and its correlation
   0.01; diffusion has 1.53 and 0.53. In regime B both models are poor: the MLP's gradient
   has the wrong sign at 90% of the $H = 4$ points, and diffusion has relative error 1.20
   ($H = 4$) and 2.39 ± 1.00 ($H = 16$).
5. **Diffusion's multi-step gradients are dominated by variance, not by a wrong model.**
   Diffusion predicts the expected return well (value error 0.03 at $H = 16$ in B, against
   0.74 for the MLP). But its per-sample pathwise gradients have a std of 16–38× the mean
   reference at $H \ge 4$ in B, and 27× at $H = 16$ in C. The true sim's per-sample std is
   only 0.3–1.7×. With K = 256 the standard error is std/16: 0.98, 2.40 and 1.67, close to
   the measured relative errors 1.20, 2.39 and 1.53. (Inference from these numbers; I did
   not rerun with more samples.) Exception: C at $H = 4$, where the standard error is 0.10
   but the error is 0.39, so there the error is mostly bias.
   Sim exact is the most accurate estimator in every multi-step setting (≤ 0.43).

## Implications for RQ2 (to discuss)

- **A distributional model is worth it when the reward is narrow in the state.** Target
  bands, tolerances and success regions are of this kind. A mean model then gives zero or
  biased gradients wherever the mean outcome misses the band, even if many outcomes hit it.
- **For event rewards (e.g. Bounce's bounce count), use a smooth surrogate; the mean model
  is enough.** The surrogate is needed with any model. In this toy, the mean model with a
  wide surrogate was more accurate than diffusion with the same surrogate.
- **Multi-step rollouts are where diffusion is needed but also where it is hardest to use.**
  Only a distributional model keeps the spread of the trajectory over many steps (C,
  $H = 16$). But pathwise gradients through a chain of 16 × 20 denoising steps have very high
  variance. For SuperMimic-style 32-step rollouts this means many samples per state,
  shorter horizons, or variance reduction. This adds to the compute concern in §4.2.
- **Hidden per-episode physics (B) is a problem for any one-step Markov model.** The rollout
  draws a new floor height at every step, while the true floor is fixed for the episode.
  Neither model handles this; it would need a latent or a history input.

## Caveats

- One toy per question, 3 seeds, no tuning of either model. The multi-step models got twice
  P3.0's training steps (both models), with no check whether more would help.
- In the multi-step toy, sim exact works well (relative error ≤ 0.43). The contact jumps here
  change the return less than the jump in P3.0, so this toy does not reproduce P3.0's
  "exact gradient points the wrong way" failure. A contact task where the jump dominates
  the return is still untested in the multi-step setting.
- $H = 1$ has no contact in the chosen $\theta$ range, so it only checks that both models fit.
- The surrogate experiments use the gradient of a different objective than the reference,
  so relative errors in that table mix bias from the surrogate with model error.
- Only s = 0.2 was run for the band, and only K = 256 for the multi-step diffusion. The
  variance explanation in finding 5 is based on the measured per-sample std, not on runs
  with larger K.
