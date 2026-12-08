# World-Model Gradients for Tactile Manipulation: SuperMimic on RoTO

**Author:** Felipe Drummond
**Status:** Draft, after advisor meeting on 2026-12-01. Replaces the earlier Dodo proposal (see git history).

---

## 1. Summary

Apply SuperMimic (learned differentiable world model + backpropagation through imagined rollouts) to the tactile manipulation tasks of the RoTO benchmark and measure how it compares with RoTO's tuned PPO baselines. Then test whether a **diffusion world model** smooths the reward-to-action gradient $\partial r / \partial a$ enough to learn faster or better on the same tasks. Finally, test two additions to the world model: predicting **proprioception** as an explicit output, and predicting **contact as a classification** problem.

---

## 2. Background

### 2.1 SuperMimic

SuperMimic (Liao et al., arXiv 2610.28480; code: `HybridRobotics/supermimic`, Apache-2.0, built on mjlab) trains humanoid motion-tracking policies with a learned simulator:

1. **Collect:** run the current policy in the simulator with small action noise; store transitions in a replay buffer.
2. **Fit the world model:** a deterministic MLP learns

$$x_{t+1} = f_\theta(x_t, a_t, c)$$

   (next simulator state), conditioned on physics settings $c$, trained on 8-step autoregressive windows. Reward $r(x)$, soft termination and the policy's observations $o(x)$ are hand-written differentiable functions of the predicted state, not learned (see `docs/decisions.md`).
3. **Improve the policy:** from real buffer states, roll out 32 imagined steps in the frozen model and backpropagate

$$J(\phi) = \sum_{t=0}^{31} \gamma^t r_t + \gamma^{32} V(x_{32})$$

   into the policy weights $\phi$, with a critic $V$ beyond the horizon.

PPO estimates action effects from sampled actions (one scalar advantage per sample); SuperMimic computes $\partial r / \partial a$ through the model, including the effect through future states. The paper reports about 3 GPU-hours versus roughly 21,000 for the previous best. The catch: the gradient is only as good as the model. PPO is noisy but unbiased; model gradients are clean but can be biased.

### 2.2 RoTO

RoTO (Robot Tactile Olympiad, `elle-miller/roto`) is an RL benchmark for tactile manipulation on Isaac Lab. Agents use joint position control and dictionary observations (proprioception, tactile, optionally vision and ground truth). The tactile signal can be binarised (contact / no contact). Each robot-task-agent combination has a PPO baseline tuned with a 40-trial hyperparameter sweep; checkpoints and logs are in `elle-miller/roto_paper_results`. The RL code lives in a separate repo, `multimodal_rl`.

Tasks used here (Shadow Dexterous Hand, 20 actuated joints):

| Task | Goal (10 s episodes) | Reward | Contact |
|---|---|---|---|
| **Baoding** | Rotate two balls around each other as often as possible | Small distance-to-target term + rotation bonus | Sustained |
| **Bounce** | Bounce a ball as often as possible | Sparse bonus per bounce | Intermittent |

The two rewards make a useful pair. Baoding has a dense term, so a deterministic world model should already give useful gradients. Bounce's reward is a sparse bonus, so $\partial r / \partial a$ through a deterministic model is zero almost everywhere. That is where smoothing should matter most.

### 2.3 Why smoothing

Contact makes the dynamics close to discontinuous. Even an exact copy of the simulator gives useless gradients at a jump (zero almost everywhere, undefined at the jump). What the policy needs is the slope of the expected reward over nearby outcomes (Suh et al., 2022). A stochastic world model that represents the spread of outcomes may give that smoothed gradient directly; a deterministic MLP gives one arbitrary smooth fit.

---

## 3. Research questions

- **RQ1 (SuperMimic on RoTO):** How does SuperMimic compare with RoTO's tuned PPO baselines on Baoding and Bounce, in final score, environment steps and GPU-hours?
- **RQ2 (distributional vs mean world model):** When does a model of the outcome distribution (diffusion) give more useful $\partial r / \partial a$ than a model of the mean (SuperMimic's MSE-trained MLP), and does this improve learning speed or final score? The P3.0 toy (`docs/p3_0_toy_diffusion.md`) found that smoothing comes from outcome spread in the training data, not from the model class: with a quadratic reward the mean model was more accurate. Expected cases where a distributional model helps: rewards strongly nonlinear in the state, event rewards with a smooth surrogate, and multi-step rollouts (P3.1). Ablation in all phases: train the world model on the policy's intended action instead of the executed one, which gives smoothed gradients even with the mean model (P1.2).
- **RQ3a (proprioception head):** Does predicting the proprioceptive observation as an explicit output of the (full-state) world model improve prediction accuracy or policy learning?
- **RQ3b (contact as classification):** Does predicting per-fingertip contact as a binary classification target, instead of as part of a continuous regression, improve prediction near contact and policy learning?

Every outcome is reportable, including negative ones (for example, SuperMimic matching PPO on Baoding but failing on Bounce, with diffusion not closing the gap).

---

## 4. Method

### 4.1 World models

All models predict the **full simulator state** (as in SuperMimic), not just the policy's observations. The policy keeps the observations RoTO defines.

| # | Model | Change vs M0 |
|---|---|---|
| M0 | SuperMimic deterministic MLP | none |
| M1 | M0 + proprioception output head | RQ3a |
| M2 | M0 + per-fingertip contact classification head (BCE) | RQ3b |
| D0 | Diffusion world model: $p(x_{t+1} \mid x_t, a_t)$ by denoising | RQ2 |
| D1 | D0 + best of the M1/M2 heads | RQ2 + RQ3 |

Contact labels come from RoTO's binary tactile signal, so the classification head needs no extra simulator instrumentation. Because RoTO's policy observes contacts, imagined rollouts need predicted contacts in any case; M0 must either include a contact predictor or use a policy without tactile input (open question, see `docs/decisions.md`).

### 4.2 Gradients through a diffusion model

Sampling with fixed noise makes each sample a differentiable function of $(x_t, a_t)$. Averaging pathwise gradients over samples estimates the gradient of the expected reward, which is the smoothed gradient argued for in 2.3. Open issues: the cost of backpropagating through many denoising steps over a 32-step rollout (candidate fixes: few-step samplers, distillation, shorter horizons), and whether the denoiser learns the outcome spread near contact at all.

### 4.3 Policy learners

PPO in the simulator (RoTO baselines, reused as-is), SuperMimic-style backpropagation through each world model, and optionally PPO inside the world model.

---

## 5. Platform

- **Simulator:** Isaac Lab + RoTO + `multimodal_rl`, run on **Modal** GPUs. Isaac Lab needs Linux and an NVIDIA GPU; nothing runs locally on macOS.
- **Integration:** SuperMimic is built on mjlab, RoTO on Isaac Lab.
  - **A (chosen, 2026-12-02):** port SuperMimic's world-model and policy learners to run on RoTO's Isaac Lab environments. Keeps the tuned PPO baselines exactly comparable. The learners, models and replay buffer appear to be separated from the simulator glue in the SuperMimic code; to be confirmed.
  - **B:** port the two RoTO tasks to mjlab and reuse SuperMimic as-is (prior art: `CumulusAlpha/Dex-Supermimic`, a SuperMimic reproduction for dexterous hands in mjlab). Costs: re-implementing tasks and tactile sensing, and re-tuning PPO baselines.

---

## 6. Metrics

- **Task score:** bounces or rotations per 10 s episode, as RoTO reports them.
- **Efficiency:** score versus environment steps, wall-clock time and GPU-hours.
- **World model:** next-state error overall and near contact changes; contact classification accuracy.
- **Gradient quality:** cosine similarity and variance of model gradients versus a smoothed simulator reference, $\nabla_a \mathbb{E}_w[R(x, a+w)]$ with $w \sim \mathcal{N}(0, \sigma^2)$, estimated from batched perturbed rollouts (evaluation only).
- 3 seeds per result; with 3 seeds only large effects are detectable, and the report says so.

---

## 7. Plan

| Phase | Work | Output |
|---|---|---|
| 0 | Isaac Lab + RoTO on Modal; reproduce one RoTO PPO baseline (Shadow Baoding) from the published checkpoint and a short training run; read SuperMimic's learner code to plan the port | Working simulator and baseline |
| 1 | SuperMimic (M0) on Baoding, then Bounce | RQ1 |
| 2 | M1, M2 heads | RQ3a, RQ3b |
| 3 | Diffusion world model (D0, D1), gradient-quality evaluation | RQ2 |
| 4 | Write-up | Report |

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| Isaac Sim on Modal (container size, GPU support) | Test first in Phase 0, before any research code |
| SuperMimic tied to mjlab | Port only the learners (option A); fall back to B if they depend on mjlab internals |
| Bounce's sparse reward gives no usable model gradient | Expected; it is the case RQ2 targets. Report M0 on Bounce as is |
| Backprop through diffusion sampling too slow | Few-step samplers, shorter imagined horizons |
| 20-joint hand plus balls: large state for the world model | Start with Baoding; reuse SuperMimic's state representation choices |

---

## References

- Liao et al., *SuperMimic*, arXiv 2610.28480 (2026). Code: `HybridRobotics/supermimic`.
- *Enhancing Tactile-based RL for Robotic Control*, NeurIPS 2025 (RoTO 1.0). Code: `elle-miller/roto`.
- RoTO 2.0 benchmark paper, ViTAC workshop at ICRA 2026, arXiv 2605.21429.
- Suh, Simchowitz, Zhang, Tedrake, *Do Differentiable Simulators Give Better Policy Gradients?*, ICML 2022, arXiv 2202.00817.
- Onoda, Parmas, Yaguchi, Matsuo, *Does "Do Differentiable Simulators Give Better Policy Gradients?" Give Better Policy Gradients?*, ICLR 2026, arXiv 2604.18161.
