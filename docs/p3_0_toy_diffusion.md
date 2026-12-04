# P3.0: Do diffusion world-model gradients approximate the smoothed gradient? (LAT-39)

Script: `scripts/p3_0_toy_diffusion.py` (CPU, ~2.5 min). Raw numbers: `outputs/p3_0/results.json`.

## Setup

A ball is thrown horizontally at speed $a$ from 1 m height toward a 0.5 m wall 1 m away. If
it clears the wall it flies on ($x = 0.6a$); if not, it bounces back. The final position
jumps by about 1.6 m at the clearance speed $a^* \approx 3.13$. Reward
$r = -(x - 2.4)^2$, best at $a = 4$. Just below $a^*$, throwing harder makes the ball
bounce back further, so the exact gradient points away from the optimum.

A diffusion model can only represent outcome spread that exists in its training data,
so three data regimes:

| Regime | Spread in the data | Reference gradient |
|---|---|---|
| A: deterministic | none | exact gradient of $r(\mathrm{sim}(a))$ |
| B: hidden physics | wall height $\sim \mathcal N(0.5, 0.1^2)$, not observed | $\partial_a\, \mathbb E_H[r]$ |
| C: unrecorded action noise | model sees intended $a$, sim ran $a + w$, $w \sim \mathcal N(0, 0.3^2)$ | $\partial_a\, \mathbb E_w[r]$ (Suh et al.'s smoothed gradient) |

Models (50k samples, 3 seeds): an MSE-trained MLP (SuperMimic-style, deterministic) and a
DDPM (eps-prediction, 100 steps). The diffusion gradient is pathwise through 20 DDIM steps
with 512 fixed noise samples. Metrics are computed on 53 actions in [2.2, 4.8]. The
gradient is 1-D, so cosine similarity reduces to sign agreement.

## Results

![P3.0](figures/p3_0_toy_diffusion.png)

Sign agreement with the reference near the jump ($|a - a^*| < 0.4$), relative error over
all actions, and where gradient ascent from $a = 3.0$ ends (mean ± std over 3 seeds):

| Regime | Estimator | Sign near jump | Rel. error | Ascent from 3.0 ends at |
|---|---|---|---|---|
| A | sim exact = reference | 1.00 | 0 | 2.0 |
| A | MLP | 0.79 ± 0.03 | 2.21 ± 0.37 | 2.0, 2.0, 2.0 |
| A | diffusion | 0.77 ± 0.03 | 2.01 ± 0.03 | 3.94, 3.93, 3.94 |
| B | reference | | | 4.23 (best: 4.30) |
| B | sim exact | **0.00** | 0.99 | 2.0 |
| B | MLP | **1.00 ± 0.00** | **0.32 ± 0.01** | 4.08, 4.07, 4.08 |
| B | diffusion | 0.94 ± 0.09 | 0.81 ± 0.20 | 3.48, 3.68, 4.56 |
| C | reference | | | 4.05 (best: 4.05) |
| C | sim exact | **0.12** | 1.03 | 2.0 |
| C | MLP | **1.00 ± 0.00** | **0.32 ± 0.01** | 3.97, 3.97, 3.97 |
| C | diffusion | 1.00 ± 0.00 | 0.58 ± 0.05 | 4.21, 4.27, 4.32 |

## Findings

1. **The problem is real.** Near contact, the exact simulator gradient (averaged over the
   same noise) points the wrong way: sign agreement near the jump is 0% (B) and 12% (C),
   and gradient ascent gets stuck at the wrong optimum ($a = 2$) in every regime.
2. **The learned models fix it, but diffusion is not needed for that.** Trained on data
   with outcome spread (B, C), both models give smoothed gradients pointing the right way.
   The deterministic MLP is *more* accurate (relative error 0.32 vs 0.58–0.81). Its MSE fit
   is the conditional mean $\mathbb E[x \mid a]$, which is already a smoothed dynamics.
   Diffusion also models the variance, but its pathwise gradients are noisy (spikes in the
   figure, even with 512 samples).
3. **The amount of smoothing comes from the data, not the model class.** With deterministic
   data (A, which is SuperMimic's setting: deterministic sim, executed actions recorded),
   neither model smooths in a controlled way. Diffusion escaping from $a = 3.0$ in A is
   because 3.0 lies inside the ~0.15-wide band where the model blurs the jump. That band
   depends on model capacity and training, so this is not a dependable benefit.

## Implications for RQ2 (to discuss)

- **A cheap smoothing knob for SuperMimic:** train the world model on the policy's
  *intended* action instead of the executed noisy one (regime C), or add unobserved domain
  randomisation (regime B). Even the deterministic MLP then gives smoothed gradients. This
  costs some prediction sharpness, and is worth an ablation in Phase 1.
- **Where diffusion could still help:** when $\mathbb E[r(x)]$ differs a lot from
  $r(\mathbb E[x])$, i.e. rewards that are strongly nonlinear in the state or outcomes that
  are multimodal. Here the reward is quadratic, so the mean model misses only the variance
  term. RQ2 should be reframed: "when does a distributional model beat a mean model for
  policy gradients?"
- **Bounce needs a smooth reward in any case.** An event-count reward is a step function of
  the state, so its pathwise gradient through *any* model sample is zero. Smoothing the
  dynamics does not help; the reward itself needs a smooth surrogate.

## Caveats

One toy problem: 1-D action, one step, quadratic reward, 3 seeds, no hyperparameter
tuning for either model. Multi-step rollouts (where model errors compound) and a nonlinear
reward are the obvious next tests.
