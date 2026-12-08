# Decisions

## 2026-12-02: Isaac Sim 5.1 / Isaac Lab 2.3.2 instead of RoTO's 4.5 / 2.1 (LAT-34)

RoTO's `environment.yml` pins Isaac Sim 4.5.0 + Isaac Lab 2.1.0, which need Python 3.10.
Modal no longer builds Python 3.10 images: client 1.7 refuses them, and the workspace's
image builder (`2026.10`) only accepts 3.11+. Pinning `modal<1.7` does not help, since
the builder check is server-side.

We use Isaac Sim 5.1.0 + Isaac Lab 2.3.2.post1 (Python 3.11, torch 2.7.0 cu128), which
RoTO's README also recommends ("latest Isaac Sim"). Same `isaaclab` 2.x API.

**Consequence:** newer PhysX, so RoTO's published numbers may not reproduce exactly.
P0.2/P0.3 check this against the published checkpoint and logs before any comparison.
The pip resolver also picked skrl 2.1.2 and rsl-rl-lib 3.0.1 (RoTO used 1.4.3 / 2.3.3);
pin them if `multimodal_rl` breaks.

Image (`modal_apps/isaac_smoke.py`): about 7.5 min to build from scratch, then cached. The
slim CUDA base image lacks the OpenMP runtime, so `libgomp1` is installed explicitly; without
it Isaac's USD libraries fail to load.

**Smoke test (2026-12-08), Isaac-Cartpole-Direct-v0 headless on a Modal L4:** no errors.
Kit startup 15.3 s; 1024 envs x 500 random-action steps in 4.77 s, i.e. about 107k
env-steps/s. Cartpole is far cheaper than the Shadow Hand, so this says nothing about RoTO's
throughput; P0.3 measures that.

## 2026-12-02: SuperMimic port plan, option A (LAT-37)

Read `HybridRobotics/supermimic` at 5fb9229.

**What its world model actually predicts:** only the next state (`Dynamics`: MLP over
normalized state, action and sim context, bf16 autocast). Reward, soft termination and
the actor's sensor observations are **hand-written differentiable functions of the
predicted state** (`representations.py`, `envs/world_model_env.py`), not learned heads.
The model loss is a weighted per-group MSE over 8-step autoregressive windows.

**Ports unchanged** (depend only on torch, tensordict, `rsl_rl.EmpiricalNormalization`):
`models.py` (`Dynamics`, `build_mlp`), `replay_buffer.py`, `learners/wm_learner.py`,
`learners/policy_learner.py` (BPTT + critic, GAE), `learners/learner_utils.py`
(optimizers, CUDA-graph capture).

**Rewrite for RoTO** (mjlab- and motion-tracking-specific):

| SuperMimic | RoTO version |
|---|---|
| `representations.py` (floating humanoid: root pose + joints, or per-body) | Fixed-base hand joints + free ball poses/velocities |
| `WorldModelEnv` (motion reference, tracking reward, anchor terminations) | Baoding / Bounce reward and termination as differentiable functions of predicted ball and hand state |
| `sim_context.py` (reads mjlab DR params) | Isaac Lab DR params, or empty if RoTO uses no DR |
| `runners/supermimic_runner.py` (`RslRlVecEnvWrapper`, `obs["full_state"]`) | Same loop on RoTO's `DirectRLEnv`; add a `full_state` key to its obs dict |
| `tasks/`, `scripts/`, `exporter.py`, viewers | Not needed |

**Consequences for the research questions** (to confirm with the advisor):

1. **Contact head (RQ3b) is required, not optional.** RoTO's policy observes binary
   fingertip contacts. In imagination those must come from the predicted state, and
   contact is not a simple function of it. So M0 on RoTO already needs a contact
   predictor, or a policy without tactile input.
2. **Proprioception head (RQ3a) may be redundant.** For a fixed-base hand, proprioception
   (joint positions, velocities) is part of the predicted state, and SuperMimic computes
   the actor's sensor from state analytically. A separate head adds nothing unless
   proprioception differs from the state (e.g. noise, filtering, tendon-coupled joints).
3. **Bounce's reward is an event count.** Written as a function of predicted ball state,
   its gradient is zero almost everywhere. This is the RQ2 case, as planned.

Verdict: option A holds. About 1,100 lines port as-is; the task-specific parts would have
to be written for either option.

## 2026-12-04: SuperMimic core ported (LAT-38)

`src/dodo_contact_wm/supermimic/`: `Dynamics`, replay buffer, world-model learner, BPTT and
actor-critic policy learners, learner utilities, copied from 5fb9229 with minimal edits
(listed in each file's header). Task-specific code sits behind two protocols in
`interfaces.py` (`StateRepresentation`, `WorldModelEnv`). CPU tests on a toy linear system:
`uv run pytest tests`.

**Open issue:** the optimizers use `torch.optim.Muon` (torch >= 2.9), but the Isaac Lab
2.3.2 image has torch 2.7. When training on Modal, either install a newer torch in the
image (Isaac Lab requires only `torch>=2.7`, so this may work) or replace Muon with Adam.

## 2026-12-08: Published RoTO checkpoints reproduce on Isaac Sim 5.1 (LAT-35)

`modal_apps/roto_eval.py` + `scripts/roto_eval.py` (RoTO 0fa344e, multimodal_rl 4ac55e8,
installed in `dodo_contact_wm.modal_images.roto_image`). Checkpoints from
`roto_paper_results/roto2_icra_results/checkpoints`, in the Modal volume `roto-data`.
Shadow Hand Baoding, `rl_only_pt` (proprioception + binary touch), deterministic actions,
512 envs x 3 episodes of 10 s on an L4. `num_rotations` is read as multimodal_rl's trainer
logs it (counter mean over envs at the end of the episode).

| Checkpoint | Rotations per episode | Mean return |
|---|---|---|
| shadow_baoding_blind_trial37 | 29.03, 28.71, 28.66 | 360.9, 357.9, 360.2 |
| shadow_baoding_blind | 34.76, 35.62, 35.41 | 408.7, 427.3, 428.0 |

The published TensorBoard logs for `shadow_rl_only_pt`
(`roto2_icra_results/icra/baoding/shadow_rl_only_pt`) have a best seed ending at
29.14 rotations / return 347.5, which `trial37` matches within episode-to-episode noise.
There is no log for `shadow_baoding_blind`. So the Isaac Sim 4.5 -> 5.1 change does not
visibly change this policy's performance.

**Baseline variance across seeds:** the seven logged runs (about 199M env steps each) end at
9.57, 29.14, 2.18, 0.00, 0.00 and 0.03 rotations; the seventh event file has no scalars.
The tuned PPO baseline fails on half its seeds, so comparisons need more than 3 seeds or a
fixed per-seed budget, and should report the distribution, not just the mean.

Notes: Isaac Lab 2.3 requires the env reset to run inside `torch.inference_mode()` when
stepping does (as in RoTO's play.py). `alive_frac` is 0 at the end of every window, i.e.
every env is done by the last step; this does not change the rotation counter read there,
and it was not investigated further.

## 2026-12-08: RoTO PPO training throughput on Modal L4 / L40S (LAT-36, P0.3a)

`modal_apps/roto_train_bench.py` + `scripts/roto_train_bench.py`: RoTO's own training path
(`train_one_seed` from `scripts/common_utils.py`), Shadow Hand Baoding, `rl_only_pt`,
4096 envs, seed 0, capped at 20M steps. Measurement only, not a usable training run.

  uv run modal run modal_apps/roto_train_bench.py --gpu L4 --max-steps-m 20
  uv run modal run modal_apps/roto_train_bench.py --gpu L40S --max-steps-m 20

**Why a wrapper instead of `train.py`:** `train.py` passes unknown args into `sys.argv` "for
Hydra" but never calls a Hydra main, so overrides such as
`agent.trainer.max_global_timesteps_M=20` are silently ignored. It also calls `main()` twice.
The wrapper sets `trainer.max_global_timesteps_M` and `experiment.wandb = 0` in the agent
config (plus `WANDB_MODE=disabled`), flushes TensorBoard every 10 s, and exits with
`os._exit(0)` after training, because `simulation_app.close()` hung for more than 150 s after
the L4 run had finished (that run was killed by the wall limit after training; no data lost).
No RoTO or Isaac Lab patches were needed on Isaac Sim 5.1 / Isaac Lab 2.3.2.

**Step accounting:** 100 of the 4096 envs are eval envs, so the trainer's `global_step` counts
3996 training envs per sim step. A PPO iteration is 32 x 3996 = 127,872 training steps
(131,072 sim env-steps including eval envs). Rates below are training steps/s, measured from
the wall times of the 9 TensorBoard eval points (every 599 x 3996 = 2.39M steps), excluding
the first interval. (multimodal_rl 4ac55e8 does not write per-update losses to TensorBoard.)

| | L4 | L40S |
|---|---|---|
| Kit ready (`AppLauncher`) | 17.2 s | 14.6 s |
| Env built, training starts | 62.1 s | 48.1 s |
| Steady state, 2.39M -> 19.15M steps | 625.1 s, **26,803 steps/s** | 370.6 s, **45,212 steps/s** |
| Per-interval range (2.39M steps each) | 26,295 - 28,052 steps/s | 43,574 - 46,551 steps/s |
| Time per PPO iteration (127,872 steps) | 4.77 s | 2.83 s |
| Sim env-steps/s incl. eval envs (x 4096/3996) | 27,474 | 46,343 |
| Peak GPU memory (nvidia-smi, 5 s polling) | 5,599 MiB | 6,236 MiB |

**Published runs, for scale:** the seven `shadow_rl_only_pt` TB logs show 772 updates over
199.6M steps, i.e. 258,944 steps per update = 32 x 8092, so **the paper used 8192 envs**, not
4096 (also consistent with eval points every 4.85M = 600 x 8092 steps). They ran at about
34,600 - 39,600 steps/s (about 1.4 - 1.6 h per run) on an unnamed local GPU. At 4096 envs, a
200M-step run does 1,564 PPO updates instead of 772, so it is not the same training recipe;
8192 envs was not measured here.

**Early learning curve** (eval envs, deterministic policy; published eval points fall at
slightly different steps):

| Steps | `mean_eval_return` L4 / L40S | Published (6 seeds), nearest step | `num_rotations` ours / published |
|---|---|---|---|
| 4.79M | 68.2 / 69.0 | 4.85M: 4.6 - 58.8 | 0.00 / 0.00 |
| 9.57M | 78.8 / 78.2 | 9.7M: 49.1 - 83.4 | 0.00 / 0.00 - 0.06 |
| 14.36M | 79.7 / 78.6 | 14.5M: 70.9 - 84.1 | 0.00 / 0.00 - 0.03 |
| 19.15M | 80.7 / 80.9 | 19.4M: 70.4 - 87.8 | 0.00, 0.02 / 0.00 - 0.02 |

Rotations are still about 0 at 20M steps in both, so this only says the early return curve is
within the published range, not that training reproduces. The two GPUs give nearly identical
curves for the same seed, as expected; they are not bitwise identical.

**Cost estimate.** Prices from modal.com/pricing and `modal billing rates` (2026-12-08):
L4 $0.000206/s ($0.74/h), L40S $0.000553/s ($1.99/h). CPU ($0.0473/core/h) and memory
($0.008/GiB/h) are billed on top; from `modal billing report` for these two runs they added
19.1% of the GPU cost on L4 ($0.0380 on $0.1995) and 9.1% on L40S ($0.0238 on $0.2620).
Run time = steps / steady rate + startup (62.1 s L4, 48.1 s L40S); excludes image pull and
container start, and assumes the steady rate holds for the whole run (not checked beyond 20M).

| | L4 | L40S |
|---|---|---|
| (a) 200M steps | 200e6/26,803 + 62 = 7,524 s = 2.09 h; x $0.000206 = **$1.55** GPU, $1.85 total | 200e6/45,212 + 48 = 4,472 s = 1.24 h; x $0.000553 = **$2.47** GPU, $2.70 total |
| (b) 50M steps | 50e6/26,803 + 62 = 1,928 s = 0.54 h; **$0.40** GPU, $0.47 total | 50e6/45,212 + 48 = 1,154 s = 0.32 h; **$0.64** GPU, $0.70 total |
| (c) 5 seeds x 200M | 5 x 7,524 s = 10.45 GPU-h (2.09 h wall if parallel); **$7.75** GPU, $9.23 total | 5 x 4,472 s = 6.21 GPU-h (1.24 h wall if parallel); **$12.36** GPU, $13.49 total |

L40S is 1.69x faster but 2.68x the price per second, so L4 is about 1.6x cheaper per step;
L40S is the choice only when wall time matters. A full run needs a function timeout above 2 h
(L4) or 1.25 h (L40S), or checkpoint/resume.

Modal calls made: L4, 964 s in the function (training done at 810 s, then the close hang),
billed $0.2375; L40S, 493 s, billed $0.2858.
