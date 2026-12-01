# Linear plan: dodo-contact-wm

Draft agreed on 2026-12-01, to be written to Linear via the `linear-personal` MCP.
Source of truth for the research content: `docs/proposal.md`.

- Project: **dodo-contact-wm** (team: the only/default team in the personal workspace)
- Priority and due dates: left empty, set by Felipe.
- Tickets exist only up to the first unresolved gate (G1). Milestones 3–6 have descriptions only.

---

## Falsifiability (pre-registration, goes into proposal §4.1 via ticket S2)

### Gradient reference
Near contact, finite-difference simulator gradients scale like 1/h and are not a valid target (proposal §3.1).
Reference gradient = **smoothed simulator gradient** ∇ₐ 𝔼_w[R(x, a+w)], w ~ N(0, σ²), estimated with batched
perturbed rollouts, reported for several σ (one equal to the policy's action noise). Validated against plain
finite differences far from contact. Quantity: ∂R_{t:t+k}/∂aₜ for k ∈ {1, 8}, later actions from the fixed policy.

### Definitions
- Contact event: any foot's contact bit changes between t and t+1.
- Near: |steps to nearest event| ≤ 2. Far: ≥ 10.
- Error: next-state error on train-standardized states, one-step and 8-step open-loop.
- 3 seeds per result.

### Thresholds
| | Supported if | Rejected if |
|---|---|---|
| H0 | Near/far median error ratio ≥ 2, bootstrap 95% CI lower bound > 1.5, all seeds; **or** near-contact gradient cosine to reference ≥ 0.2 below far | Ratio CI upper bound < 1.5 **and** cosine gap < 0.1. In between counts as rejected for the M3/M4 decision |
| Data vs. model | With 4× data, ratio stays ≥ 2 and near error drops < 20% → representation | Ratio < 1.5 → coverage |
| Two clusters | Flip rate ≥ 0.2 → mixture justified | Flip rate < 0.05 → one blob, smoothness only |
| H1 | M1 or M2 lowers near error ≥ 20% vs strongest M0 variant, far error worse by ≤ 5% | Drop < 10% |
| H2 | M3/M4 median near cosine ≥ best M0 variant + 0.15 at policy-noise σ | Gap < 0.05 |
| H3 | At equal GPU-hours, best model has ≥ 15% lower tracking error or ≥ 50% fewer falls than M0, all 3 seeds beat M0 median | Otherwise |

Flip rate = share of near-contact states where ≥ 5% of 64 perturbations (size 1e-3) change a contact bit at t+1.
With 3 seeds only large effects are detectable; state this in the report.

### Baselines
- M0-big: M0 with M3's parameter count.
- M0-rw: M0 with near-contact samples upweighted.
- M0 + blended (α-order) estimator (Suh et al.). Required for H2/H3.
- PPO-in-sim compared at equal sim steps and equal GPU-hours.
- Optional: PPO inside the world model.
- Flat-ground velocity tracking may saturate; decide at G2 whether to move to a contact-heavier task.

### Off-ramps
| Off-ramp | Trigger | Pivot |
|---|---|---|
| OR-0 Proxy robot | Dodo sim model (§11 Q4) not usable by a chosen date | Stock mjlab robot; Dodo at the end |
| OR-1 No problem | H0 rejected | Retry H0 once on rough terrain; else study M0 gradient quality vs reference and blended estimator, report negative result |
| OR-2 Data coverage | More data fixes it | Drop M3/M4; near-contact data collection/reweighting, plus M1/M2 |
| OR-3 One blob | Flip rate < 0.05 | Drop mixture; M1/M2 plus estimator blending |
| OR-4 Time | Phase 3 not done by a chosen date | Cut Phase 4 (pushing) |

---

## Milestones

| # | Milestone | Gate | Decision |
|---|---|---|---|
| 1 | Setup (Phase 0) | G0 | Dodo model confirmed (or OR-0), PPO walks, M0 trains on Dodo data |
| 2 | Step 0 diagnostic (Phase 1) | G1 | H0, data vs. model, one blob vs. two clusters → branch |
| 3 | Model ladder on Dodo (Phase 2) | G2 | Which model goes to policy training; contact-heavier task or not |
| 4 | Policy on Dodo (Phase 3) | G3 | H3; whether Phase 4 runs (OR-4) |
| 5 | Planar pushing, optional (Phase 4) | — | — |
| 6 | Write-up (Phase 5) | — | — |

---

## Tickets

### Milestone 1: Setup
- **S1 · Send §11 questions to the instructor.** Done when: answers recorded in `docs/decisions.md`. Q4 blocks S4.
- **S2 · Pre-register thresholds and off-ramps.** Add §4.1 to the proposal from this file. Done when: committed before any Step 0 data exists.
- **S3 · mjlab + Modal round trip.** Train a stock mjlab velocity task on Modal ~10 min, replay the checkpoint on the Mac. Done when: policy runs in the Mac viewer.
- **S4 · Load Dodo in mjlab.** Done when: 1000 zero-action steps, no NaNs, plausible motion in the viewer.
- **S5 · Per-foot contact bits and forces.** Fix and record solver settings. Done when: drop-test plot shows bits switching, standing force ≈ m·g.
- **S6 · Dodo velocity-tracking task in mjlab.** Port the 2 tracking rewards from Genesis `dodo_velocity`. Done when: random policy runs, rewards logged.
- **S7 · PPO baseline on Modal.** Done when: walks at commanded speeds; tracking error, falls, GPU-hours logged. Also the Step 0 data policy.
- **S8 · SuperMimic smoke test on its own task.** Done when: short Modal run shows world-model loss decreasing.
- **S9 · Time-boxed literature check.** Prior work on contact-aware learned world models. Done when: notes in `docs/related.md`.

### Milestone 2: Step 0 diagnostic
- **D1 · Deterministic state restore.** Done when: restored state + step matches original trajectory within 1e-6.
- **D2 · Collect dataset.** PPO policy with action noise; store state, action, next state, reward, contact bits, forces, physics settings c. Collect 4N, subsample N and 2N. Done when: contact-event count and near-contact share reported.
- **D3 · Adapt SuperMimic world model to Dodo (M0).** Done when: overfits one batch, loss ≈ 0.
- **D4 · Train M0 on N, 3 seeds.** Done when: held-out one-step and 8-step errors logged.
- **D5 · Error vs. time to contact.** Signed steps to nearest event, per foot. Done when: plot plus near/far ratio with bootstrap CI.
- **D6 · Smoothed reference gradient tool.** Done when: agrees with finite differences far from contact (cosine > 0.99). Can slip to Phase 2.
- **D7 · M0 gradients vs. reference, near vs. far.** Done when: cosine vs. time-to-contact plot.
- **D8 · Perturbation test (§7.3).** Done when: flip rate and next-state histogram.
- **D9 · Retrain M0 on 2N and 4N, 3 seeds each.** Done when: near/far ratio vs. data size plot.
- **D10 · Gate G1 decision.** Apply S2 thresholds, pick branch. Done when: decision in `docs/decisions.md`, milestones 3+ rewritten in Linear.

### Dependencies (Linear "blocked by")
- S1 → S4 → S5 → S6 → S7 → D2
- S3 → S7
- S8 → D3
- D2 → D3 → D4 → D5, D7, D9
- D1 → D6 → D7
- D1 → D8
- D5, D7, D8, D9 → D10
