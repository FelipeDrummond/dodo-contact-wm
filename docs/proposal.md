# Contact-Mode World Models for Gradient-Based Policy Learning

**Course:** Dodo Alive! Simulation & Control (ATARI Lab, TUM), WS 2026/27
**Author:** Felipe Drummond
**Status:** Proposal draft, to discuss with the instructor

---

## 1. One-line summary

Extend SuperMimic's learned, differentiable world model with an explicit **contact mode** (touch / no touch) and **contact force** prediction, and test whether this gives the policy better gradients around contact. We start with the Dodo biped and a simple manipulation task, and leave diffusion world models and harder tasks for later.

---

## 2. Background: what SuperMimic does

SuperMimic (Liao et al., UC Berkeley, arXiv 2610.28480) trains humanoid motion-tracking policies with a learned simulator:

1. **Collect:** run the current policy in the simulator (MuJoCo Warp) with small action noise and store the transitions in a replay buffer.
2. **Fit the world model:** a deterministic MLP learns

$$x_{t+1},\ r_t,\ o_t,\ d_t = f_\theta(x_t, a_t, c)$$

   (next state, reward, noise-free observation, termination), conditioned on physics settings $c$ (friction, joint offsets, center-of-mass shift). It is trained on 8-step autoregressive windows.
3. **Improve the policy:** starting from real buffer states, roll out 32 imagined steps inside the frozen model and backpropagate

$$J(\phi) = \sum_{t=0}^{31} \gamma^t r_t + \gamma^{32} V(x_{32})$$

   directly into the policy weights $\phi$. A critic $V$ covers the future beyond the horizon.

**Why it works:** PPO estimates the effect of an action on the reward by sampling noisy actions and comparing scores (one scalar advantage per sample). SuperMimic computes the derivative $\frac{\partial r}{\partial a}$ exactly through the model, including the effect through future states. This gives much less noisy gradients: roughly 3 GPU-hours instead of about 21,000 for the previous best (SONIC), and 64 times fewer imagined steps than PPO trained inside the same world model.

**The catch:** the gradient is only as good as the model. PPO is noisy but unbiased for the simulator; the model gradient is clean but can be biased.

---

## 3. Problem

Contact is a jump. A foot in the air keeps falling; a foot on the ground stops. A smooth deterministic MLP can only learn a soft step, so near contact:

- its predictions are blurred,
- its gradients are confidently wrong (non-zero where nothing changes, very large near the boundary).

SuperMimic avoids this rather than solving it: it skips sudden pushes, evaluates on flat ground only, and does not measure gradient bias. Object dynamics and manipulation are listed as open questions.

Two observations shape this project:

1. **A perfect model is not the goal.** Even an exact copy of the simulator gives useless gradients at a jump (zero almost everywhere, undefined at the jump). The policy needs the slope of the reward averaged over nearby outcomes. Some smoothing is useful; the question is how much and where (Suh et al., 2022).
2. **Near contact, the outcome is close to two-valued.** Tiny changes in state or action decide "touch" or "no touch". A model that represents this explicitly can also expose how the action changes the *probability* of contact, which a single smooth prediction hides.

---

## 4. Research questions and hypotheses

**Main question:** Does an explicit contact-mode world model give better policy gradients near contact than SuperMimic's smooth deterministic model?

- **H0 (diagnosis):** The baseline model's prediction error and gradient error rise sharply near contact events.
- **H1 (model accuracy):** Supervising contact modes and forces reduces prediction error near contact.
- **H2 (gradient quality):** The mixture model's gradients match finite-difference gradients from the simulator better near contact.
- **H3 (policy):** Better gradients near contact give better tracking or task success for the same compute.

Every outcome is reportable, including negative ones (for example, if more data alone fixes the problem, the issue is coverage, not representation).

---

## 5. Method

### 5.1 Contact-mode world model ("simple blobs")

Replace the single prediction with a mixture over contact modes $m$:

$$p(x_{t+1} \mid x_t, a_t) = \sum_{m} p(m \mid x_t, a_t)\, \mathcal{N}\big(\mu_m(x_t,a_t), \Sigma_m\big)$$

- One shared network body, a classification head for $p(m \mid x, a)$, and one mean (and variance) head per mode.
- **Contact labels** come from the simulator. Each foot (or fingertip) gets its own contact bit, so the biped has $2^2 = 4$ joint modes per step. Predicting each contact separately keeps this manageable.
- **Force head:** predict contact impulse per step (or normal force), normalized, with a Huber loss, as auxiliary supervision and as a mode signal.

### 5.2 Gradient through the mixture

For one step, the expected reward gradient splits into two terms:

$$\nabla_a \mathbb{E}[r] = \sum_m \Big[ \nabla_a p(m \mid x,a)\; \mathbb{E}[r \mid m] + p(m \mid x,a)\; \nabla_a \mathbb{E}[r \mid m] \Big]$$

- **Second term** (outcome within a mode): smooth, computed by backpropagation as in SuperMimic.
- **First term** (how the action changes the chance of contact): analytic for one step. Over a 32-step rollout the mode paths explode, so modes are sampled along the rollout and this term is estimated with a score-function (PPO-style) estimator, or blended with the pathwise term (in the spirit of Suh et al.'s $\alpha$-order estimator).

### 5.3 Model ablation ladder

| # | Model | Contact information |
|---|---|---|
| M0 | SuperMimic baseline (deterministic MLP) | none |
| M1 | M0 + contact bit as auxiliary loss | loss only |
| M2 | M0 + contact force as auxiliary loss | loss only |
| M3 | Contact-mode mixture (Section 5.1) | on the gradient path |
| M4 | M3 + force head | on the gradient path |

Policy learners compared: PPO in the simulator, SuperMimic-style backpropagation through each model, and (for M3/M4) the blended estimator.

---

## 6. Platforms and tasks

### 6.1 Dodo biped (first)
- Task: velocity tracking or simple motion tracking on flat ground, then small steps or rough terrain.
- Why: the course robot; two feet keep the number of contact modes small ($2^2$).
- To confirm with the lab: Dodo's simulation model, [degrees of freedom], available controllers and reference motions.

### 6.2 Simple manipulation (second)
- Task: **planar pushing**, where a pusher moves a block to follow a target trajectory on a table.
- Why: contact is made and broken often, friction matters, the state is small, and it runs fast in MuJoCo. Contact errors directly change where the object goes.
- Use an existing environment instead of building one.

---

## 7. Experiments and metrics

**Step 0: one-day diagnostic (before building anything)**
1. Train the baseline model (M0) on Dodo data.
2. Plot prediction error against time to the nearest contact event. (Tests H0.)
3. Near contact, perturb state or action by about $10^{-3}$ and plot the next-state distribution. Two clusters justify the mixture model; one tight blob means the problem is smoothness only.
4. Retrain with 2x and 4x more data. If error near contact barely drops, the problem is representation (go to M3); if it drops a lot, it is data coverage.

**Metrics**
- Prediction error: overall and within a window around contact changes.
- Contact classification accuracy, force error.
- Gradient quality: cosine similarity and relative error versus finite-difference gradients from the simulator, on a fixed evaluation set (expensive, so evaluation only).
- Gradient variance across seeds.
- Policy: tracking error / task success, falls, GPU-hours to a fixed performance level.

---

## 8. Plan

| Phase | Weeks | Work | Output |
|---|---|---|---|
| 0 | 1 to 2 | Read SuperMimic, Suh et al. 2022 and the 2026 follow-up; run a public SuperMimic reimplementation; set up Dodo in sim | Working baseline |
| 1 | 3 | Step 0 diagnostic on Dodo | Error-vs-contact plot, decision on model type |
| 2 | 4 to 6 | M1 to M4 on Dodo, gradient-quality evaluation | Ablation table (H1, H2) |
| 3 | 7 to 8 | Policy training on Dodo with best models vs PPO | H3 result on Dodo |
| 4 | 9 to 11 | Planar pushing: repeat diagnostic and best model | Manipulation result |
| 5 | 12 | Write-up, presentation | Report |

Phase 4 is the first thing to cut if Dodo takes longer.

---

## 9. Later (beyond this semester)

- **Diffusion world model:** replace the Gaussian blobs when the data shows outcome shapes a few Gaussians cannot fit (sliding, rolling, many simultaneous contacts). Main issues to solve: cost of backpropagating through many denoising steps, and the missing "which outcome" gradient term.
- **Harder manipulation:** in-hand cube rotation, then fine dexterous tasks.
- **Hardware:** distill to a policy and deploy on Dodo or the lab quadruped; real contact randomness makes a stochastic model more justified there.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Two domains (biped + manipulation) in one semester | Dodo first; manipulation only if Phase 3 is on time |
| Compute (SuperMimic used H100s) | Small robot, narrow tasks, short training runs |
| Simulator contact forces depend on solver settings | Fix settings everywhere; predict impulse or contact bits rather than raw force |
| Mode paths explode over long horizons | Per-contact modes, sampled modes along rollouts, short horizon plus critic |
| Diagnostic shows no problem near contact | Report it; pivot to data-coverage or estimator-blending question |
| Prior work already did this with learned models | Literature check in Phase 0 |

---

## 11. Questions for the instructor

1. Is a project that starts on Dodo and extends to planar pushing in scope for the course?
2. What GPU access is available, and how much?
3. Is a simulation-only result enough, with hardware as a bonus?
4. Which Dodo simulation model and reference motions should we use?

---

## References

- Liao et al., *SuperMimic*, arXiv 2610.28480 (2026).
- Suh, Simchowitz, Zhang, Tedrake, *Do Differentiable Simulators Give Better Policy Gradients?*, ICML 2022, arXiv 2202.00817.
- Onoda, Parmas, Yaguchi, Matsuo, *Does "Do Differentiable Simulators Give Better Policy Gradients?" Give Better Policy Gradients?*, ICLR 2026, arXiv 2604.18161.
- Bishop, *Mixture Density Networks*, 1994.
