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

## 2026-12-08: One full PPO baseline run; seed 0 fails like half the published seeds (LAT-36, P0.3b)

`modal_apps/roto_train.py`, Shadow Hand Baoding, `rl_only_pt`, 8192 envs, seed 0, 200M steps,
L4, detached. Finished cleanly in 7,186 s (2.0 h). Outputs in volume `roto-data:/runs/baoding_rl_only_pt_8k_s0/`
and locally in `outputs/p0_3b/`. Steady rate from TensorBoard wall times: 28,233 training steps/s.
(An earlier progress-bar estimate of ~43k steps/s was wrong.)

Training-time eval (`num_rotations` / `mean_returns`), ours vs the six published seeds
(`roto_paper_results` f26da35, `icra/baoding/shadow_rl_only_pt`):

| Run | 48M | 102M | 150M | 199M |
|---|---|---|---|---|
| **ours, seed 0** | 0.00 / 80.9 | 0.00 / 83.5 | 0.00 / 82.4 | **0.00 / 76.6** |
| published A | 0.01 / 87.9 | 0.00 / 90.2 | 1.46 / 90.5 | 9.57 / 176.2 |
| published B | 0.00 / 82.7 | 7.54 / 155.4 | 20.68 / 274.6 | 29.14 / 347.5 |
| published C | 0.03 / 84.9 | 0.06 / 85.2 | 0.00 / 85.6 | 2.18 / 107.4 |
| published D, E, F | about 0 / 82-89 | about 0 / 82-89 | about 0 / 86-87 | 0.00-0.03 / 84-90 |

Our seed sits on the same plateau as the failing published seeds (return about 80-90, no
rotations). The best checkpoint has a max of 0.02 rotations, so it was not evaluated separately.
Counting our run, 1 of 7 seeds reaches the published headline result (29 rotations) and 2 of 7
exceed 5 rotations. **Consequence:** this baseline is bimodal. Any comparison against it (and
IC.1 in LAT-44) needs either many seeds (about 10 per cell) reporting the success fraction, or a
more reliable recipe first (e.g. longer training; the successful seeds were still rising at 200M).

## 2026-12-08: Two runs per L4 do not pay off (LAT-36, P0.3c)

`modal_apps/roto_throughput.py`: 8192 envs, 15M steps, cpu=8 requested, nvidia-smi sampled every
5 s. Rates are training steps/s from TensorBoard wall times, first interval excluded (only 3
intervals per run, so about +-5%).

| Config | Steps/s per run | Total steps/s | GPU memory | GPU util (median) |
|---|---|---|---|---|
| 1 run, default CPU (the full run above) | 28,233 | 28,233 | 8.3 GB | 29-57% (spot checks) |
| 1 run, cpu=8 | 30,710 | 30,710 | 8.3 GB | 54% |
| 2 runs, cpu=8 | 18,991 / 19,030 | 38,021 | 16.6 GB | 86% |

Two runs fill the GPU (86% util) and give 1.35x the total throughput, but each run is 1.6x
slower, and the 8 CPU cores ($0.38/h) cost about half the L4 itself ($0.74/h). Per 200M-step
seed: 1 run/L4 ≈ 2.0 h, ≈ $1.76; 2 runs/L4 ≈ 2.9 h wall, ≈ $1.65. A 3rd run would not fit
(about 25 GB on a 24 GB L4). **Decision:** multi-seed baselines run as one seed per L4
container, launched in parallel. The low single-run utilisation most likely comes from per-step Python and
kernel-launch overhead in the PPO loop (not profiled); more CPU cores gave only +9%.

## 2026-12-09: Shadow Baoding dataset recorded; Baoding state code matches the simulator (LAT-48)

`modal_apps/roto_record.py` + `scripts/roto_record.py` (field list in the script's docstring).
Volume `roto-data:/datasets/baoding_v1/{blind,trial37,failed_s0}.pt`, 746 MB each; checks in
`outputs/p0_7/baoding_v1/`. Each file has 1200 steps x 512 envs = 614,400 transitions (about
1.84M in total), stored as `{"data", "meta"}` with tensors shaped (steps, envs, ...).
Dimensions: full state 74, prop 80, touch 17, actions 20.

Env i has Gaussian action noise of std [0, 0.05, 0.1, 0.2][i % 4] added to the deterministic
action. **Split:** test = envs 448-511, train = envs 0-447. This keeps episodes whole and all
noise levels in both sets. `next_state` is taken before the env reset and before the goal update.

Checks against the simulator, over all 1.84M transitions: reward error at most 1e-6; goal rule,
termination and state continuity exact. Median ball position error of the semi-implicit
integration, given the true velocities, is 0.2-0.8 mm per step and coordinate (success tolerance 10 mm).

| Policy | Goal switches per 600 steps, noise 0 / 0.2 | Terminations / time-outs |
|---|---|---|
| blind | 36.9 / 36.0 | 118 / 919 |
| trial37 | 29.0 / 28.9 | 38 / 988 |
| failed_s0 | 0.0 / 0.0 | 0 / 1024 |

The zero-noise rates agree with the P0.2 evaluation (about 35 and 29 rotations).

**Limitation:** noise of std 0.2 barely changes behaviour and only 156 episodes end in a drop, so
the data covers a narrow region around three policies. Use it for open-loop model tests. A policy
optimised through a model trained only on it would soon leave the data; SuperMimic's loop
avoids this by collecting new data as the policy changes.

## 2026-12-09: Swapped-touch dataset, and how much the published policies rely on touch (LAT-49)

The policies that recorded `baoding_v1` read touch, so their actions (part of `prop`) can reveal the
contacts to a model that gets no touch. `roto_record.py --swap_touch` feeds the policy in env i the
touch of env i-4 (same action noise). Volume `roto-data:/datasets/baoding_swaptouch_v1/`, otherwise
the same format. Goal switches per 600 steps without noise fall from 36.9 to 16.8 (`blind`) and from
29.0 to 6.0 (`trial37`), with about 3,000 drops. These trained policies depend on touch; that does
not show that a policy trained without touch would do worse.

## 2026-12-09: History does not replace touch for predicting contacts; it partly does for the balls (LAT-49, IC.0b)

`scripts/ic0b_history.py`, results in `outputs/ic0b/v1/`. From K frames of `prop` (with or without
touch) up to t, plus the action at t, predict the contacts at t + 1 and the balls at t + 1. The two
balls are identical, so ball errors are up to swapping them. Swapped-touch data, GRU, test envs
448-511, mean of 3 seeds. Seed std is at most 0.002 for the contact loss and 0.23 mm for the balls.

Contact loss (NLL, lower is better) and ball position error at t + 1, `blind` / `trial37`:

| History K | Contacts, no touch | Contacts, touch | Balls mm, no touch | Balls mm, touch |
|---|---|---|---|---|
| 1 | 0.180 / 0.201 | 0.161 / 0.183 | 6.53 / 8.20 | 6.00 / 7.51 |
| 4 | 0.181 / 0.202 | 0.165 / 0.186 | 6.40 / 7.70 | 5.48 / 6.52 |
| 16 | 0.187 / 0.206 | 0.162 / 0.183 | 6.06 / 6.96 | 4.72 / 5.75 |
| 64 | 0.190 / 0.209 | 0.162 / 0.184 | 6.19 / 7.26 | 4.76 / 5.86 |
| No change (reads the true contacts and balls at t) | 0.440 / 0.459 | same | 5.01 / 4.57 | same |
| Policy mean | 0.613 / 0.618 | same | 23.1 / 26.1 | same |

- **Contacts:** one frame of `prop` already gives most of it (AUROC 0.97 for the current contacts).
  It includes the joint position error, which reacts to load. More history does not help, and the
  gap to touch stays.
- **Balls:** 16 frames without touch match or beat 1 frame with touch, but not touch with the same
  history. History helps more when touch is also there (about 21-23% against 7-15%).
- **64 frames are never better than 16.** Long-history models overfit: their best checkpoint comes
  early. More data could change this.
- `failed_s0` barely moves the balls, so all its cells are close (1.4-1.7 mm).
- The MLP on stacked frames agrees, and gets worse at K = 64.
- **Action leak:** on `baoding_v1`, one frame without touch gives AUROC 0.998 for the current contacts,
  against 0.967 on swapped touch (MLP). Behaviour also differs between the two datasets, so this
  is not purely the leak. `baoding_v1` must not be used to claim that contacts can be recovered.

Limits: same three policies in training and test, windows need 64 earlier frames in the episode,
one-step supervised prediction rather than control.

**Decision for LAT-44 (confirmed 2026-12-10):** on hold. Going from 4 to 16 frames without
touch improves the balls by only 5-10%. PPO seeds are bimodal, so 3 cells x 10 seeds (about $53)
would probably not resolve such an effect. If it runs: `prop` + touch / 4, `prop` / 4, `prop` / 16,
10 seeds per cell, and no 64-frame cell.

## 2026-12-09: First Baoding world model: 33-frame training windows make 32-step predictions usable (LAT-50, P1.4)

`scripts/p1_4_world_model.py`. SuperMimic's world model (3 x 2048 MLP, batch 2048, lr 2e-4, 3000
updates of 10 gradient steps) on `baoding_v1`, train envs 0-447. Scored on 4096 open-loop windows per
policy from test envs 448-511, replaying the recorded actions. 3 seeds, mean over seeds. Results in
`outputs/p1_4/{v1,windows}/`, models in `roto-data:/p1_4/`.

**SuperMimic's 8-frame window** (`v1`). Mean ball position error in mm at 1 / 8 / 16 / 32 / 60 steps:

| Version | blind | trial37 | failed_s0 |
|---|---|---|---|
| executed action | 1.35 / 4.56 / 14.9 / 71.5 / 201 | 2.18 / 6.10 / 11.9 / 42.6 / 105 | 0.64 / 2.00 / 9.3 / 51.2 / 109 |
| intended action | 1.39 / 4.58 / 15.3 / 73.6 / 259 | 2.20 / 6.13 / 11.6 / 33.4 / 100 | 0.71 / 2.17 / 9.9 / 47.3 / 163 |
| trained without trial37 | 1.30 / 4.36 / 14.1 / 54.7 / 155 | 4.25 / 28.4 / 33.6 / 35.6 / 49.5 | 0.64 / 1.91 / 8.8 / 49.8 / 153 |
| balls stay still | 5.9 / 34.0 / 40.1 / 10.2 / 13.8 | 6.9 / 31.5 / 44.0 / 32.0 / 43.9 | 1.0 / 3.2 / 3.9 / 4.4 / 4.7 |
| constant velocity | 2.7 / 47.9 / 105 / 185 / 361 | 4.4 / 61.7 / 126 / 241 / 440 | 1.3 / 11.4 / 22.5 / 44.7 / 83.9 |

"Balls stay still" looks good near 32 steps for `blind` only because its rotation nearly repeats.

**Training window** (`windows`, executed action, fresh runs). Same metric at 8 / 16 / 32 / 60 steps:

| Window | blind | trial37 | failed_s0 | Training time |
|---|---|---|---|---|
| 8 | 4.46 / 14.5 / 72.8 / 185 | 6.10 / 12.0 / 41.6 / 101 | 1.96 / 9.7 / 60.0 / 190 | 19 min |
| 17 | 3.40 / 3.99 / 10.7 / 11.2 | 4.77 / 5.20 / 12.1 / 21.5 | 1.43 / 1.55 / 9.3 / 7.1 | 36 min |
| **33** | 3.56 / 3.74 / **3.99** / 9.8 | 4.75 / 4.88 / **5.05** / 5.6 | 1.45 / 1.44 / **1.53** / 7.9 | 66 min |

| At 32 steps, blind / trial37 | Window 8 | Window 17 | Window 33 |
|---|---|---|---|
| Predictions within 10 mm (success tolerance) | 0% / 4% | 49% / 49% | 98% / 98% |
| Mean joint error (rad) | 1.09 / 0.54 | 0.18 / 0.22 | 0.05 / 0.06 |
| Goal bonuses foreseen (recall) | 61% / 57% | 86% / 96% | 93% / 99% |
| Return correlation | 0.27 / 0.53 | 0.24 / 0.69 | 0.37 / 0.91 |
| Ball error in mm, given the true joints | 5.8 / 6.5 | 4.6 / 5.2 | 4.5 / 5.0 |

- **Cause of the blow-up: joint drift.** Given the true joints at every step, even the 8-frame model
  keeps the balls at about 6 mm out to 60 steps. Training as far as the model is rolled out removes
  the drift. One-step error is unchanged (1.40 against 1.35 mm, `blind`).
- **Contact changes** are harder but not a failure point. One-step error with / without a contact change,
  33 frames: 1.48 / 0.86 mm (`blind`), 2.27 / 1.70 mm (`trial37`).
- **Past the training window it can still drift**: at 60 steps the seeds disagree (9.8 +- 5.7 mm, `blind`).
- **Executed against intended action (LAT-41):** executed is slightly better at short range; differences
  at 32 steps are within seed spread. Says nothing about gradients, the reason for the ablation.
- **Unseen policy:** the 8-frame model does not transfer to `trial37`. Not retested with 33 frames.

**Decision:** build the full training loop, with a 33-frame world-model window (32 predictions, equal to
SuperMimic's policy horizon) instead of 8. Each update takes about 3.4x longer (1.3 s against 0.4 s on an L4).

**Limits:** the model replays recorded actions of policies it was trained on, and those actions carry
information about the state (see the leak above). A policy optimised through the model will choose
new actions, so expect larger errors there. Gradient quality is untested.

## 2026-12-10: First SuperMimic loop runs; the world model was blind to drops (LAT-51, P1.5)

`modal_apps/roto_supermimic.py` + `scripts/roto_supermimic.py`: simulator, world model and policy in one
process on an L4, 4096 envs. Three runs of 20M steps, seed 0. "r" is the replay ratio, "p" the policy
batches per round. Evaluation: `scripts/roto_supermimic_eval.py`, RoTO's protocol (deterministic, 512 envs x 3
windows of 599 steps; return up to the first drop), one checkpoint per run, in `outputs/p1_5/eval_short.json`.

| Run | Wall time | Rotations | Return | Steps to first drop (mean) | Goal switches per 600 steps, summed across drops |
|---|---|---|---|---|---|
| r16_p1 | 24 min | 0.48 | 9.2 | 67 | 1.9 |
| r16_p4 | 32 min | 0.27 | 12.1 | 86 | 2.5 |
| r64_p1 | 61 min | 0.69 | 14.7 | 83 | 4.7 |

PPO at about 19M steps (P0.3a): 0.00-0.02 rotations, return about 81. So these policies rotate earlier than
PPO but drop the balls early; by return they are far worse. They also see the full state, PPO does not.
**Goal switches summed across drops are not RoTO's rotations**: RoTO's counter is zeroed at every drop.

**The policy exploits the world model.** From the same states, over the next 32 steps:

| Run | Drop: real / imagined | Goal switches: real / imagined | Real drops the model foresees: own imagination / real actions replayed |
|---|---|---|---|
| r16_p1 | 53% / 6% | 0.09 / 0.69 | 11% / 22% |
| r16_p4 | 29% / 1% | 0.05 / 2.62 | 5% / 13% |
| r64_p1 | 35% / 5% | 0.12 / 0.83 | 14% / 27% |

**A cause: drops were mostly missing from the training data.** SuperMimic's sampler rejects windows with an
episode end inside. With our 33 frames, lives shorter than 33 steps are never used: 67%, 68% and 23% of
lives in the three runs (under 0.1% with 8 frames). Steps just before a drop are rarely drawn, and the
final state was never stored, because the env resets inside `step()`. The logged `model_error_mm` of these runs
hid this, since it also skipped windows with a drop.

**Fix:** windows may run into a drop, the true final state is stored and used as a target, and later steps are
masked (`ReplayBuffer.sample_masked`, `tests/test_masked_windows.py`). In the smoke run all captured final
states are past RoTO's drop limits. `model_check` now includes drops and logs the share foreseen. Whether
this improves the policy is being tested with r16_p4 and r64_p1 at 20M steps, same seed.

### Reruns with the fix (cancelled early) and where the model diverges

Both reruns were cancelled after about 30 min when the local session ended: `modal run --detach` with `.remote()` still
depends on the client. Last checkpoints: fix_r16_p4 at 16.4M steps, fix_r64_p1 at 8.2M (`eval_fix_partial.json`).
Real drops foreseen with real actions replayed: 13% -> 36% (r16_p4), 27% -> 46% (r64_p1). Steps to first drop
86 -> 206 and 83 -> 120; return 12 -> 27 and 15 -> 17. Better, but the checkpoints are at different steps, it is one
seed, and drops during late r16_p4 training did not fall (8.4 -> 9.1 per 600 steps).

`scripts/p1_5_divergence.py` (offline, 512 envs x 2 episodes of real rollouts per checkpoint; `divergence.json`):

- **Drops are the balls flying apart, not falling**: 93-98% of them in the fixed runs exceed the 15 cm limit. In fix_r64_p1 the
  balls touch (3.8 cm) until about 12 steps before the drop, then separate at up to 1.6 m/s.
- **The model misses the onset.** Replaying real actions from d steps before a drop it sees, for d = 1 / 2 / 4 / 8 / 16:
  91 / 73 / 32 / 9 / 3% (fix_r64_p1) and 86 / 60 / 30 / 9 / 1% (fix_r16_p4).
- **Most fake rotations come after the split.** 93-99% of imagined goal switches have no real one within 3 steps;
  72-85% of those come after divergence (mean ball error > 2 cm, or a real drop not imagined).
- **Divergence is predictable from the imagined state.** An MLP on (imagined state, action, step) predicts "diverged by
  now" with AUC 0.98-0.99 on held-out envs, against 0.84-0.93 from the step number alone; at a fixed step it is
  0.95-0.99. With a 1 or 3 cm threshold the overall AUC stays at 0.97 or above. Same policy and model for training
  and test: it is untested whether a critic keeps up while both change.

| Cut the imagined rollout at | Mean steps kept | Fake rotations kept | Matching rotations kept | Real drops inside |
|---|---|---|---|---|
| fix_r64_p1: fixed 8 / fixed 16 | 7.8 / 15.4 | 5% / 19% | 54% / 85% | 26% / 53% |
| fix_r64_p1: critic / true divergence | 18.6 / 18.8 | 9% / 14% | 63% / 79% | 11% / 9% |
| fix_r16_p4: fixed 8 / fixed 16 | 7.9 / 15.7 | 5% / 39% | 62% / 84% | 26% / 52% |
| fix_r16_p4: critic / true divergence | 12.5 / 12.5 | 29% / 28% | 79% / 78% | 11% / 9% |

**Consequence for an adaptive horizon:** the cut falls before about 90% of real drops, because the drop is the divergence.
Cutting alone therefore removes the fake reward but also hides the drop. The value at the cut has to carry that risk, and ours
cannot: `_fit_critic` trains it only on imagined rollouts. It would need training on real transitions from the replay
buffer. A fixed 8-step horizon is a strong, simple baseline that the adaptive one has to beat.

### Why the reward does not stop the policy from dropping the balls

RoTO has no drop penalty (`compute_rewards`: dense term + 10 per goal switch). A drop only ends the episode, so it costs
the future reward. The world model does not learn reward or termination either: both are exact rules applied to the
*predicted* balls. If the predicted balls stay together, no drop is scored and no gradient points away from it.

The value critic could still carry the risk, but ours is fitted to imagined rollouts. `scripts/p1_5_real_critic.py`
fits the same network to real discounted returns (3/4 of the envs, tested on the rest, frozen policy; RoTO units):

| Mean value | Real return | Our critic (imagined data) | Same critic, real data |
|---|---|---|---|
| fix_r64_p1: all states | 7.8 | 37.4 | 7.8 |
| fix_r64_p1: 16 / 8 steps before a drop | 1.9 / 0.8 | 41.0 / 28.1 | 2.5 / 0.7 |
| fix_r16_p4: all states | 8.9 | 78.2 | 9.0 |
| fix_r16_p4: 16 / 8 steps before a drop | 2.4 / 1.0 | 77.4 / 60.0 | 3.5 / 1.1 |

Correlation with the real return over states: 0.44 (ours) against 0.83-0.84 (real data). So the warning is visible in the state at
least 16 steps ahead, when the world model sees 1-3% of drops. Untested: whether its gradient improves the policy, and
whether it keeps up in the loop, where the replay buffer holds data from older policies.

### The real-data critic in the loop: accurate, but the policy does not improve

`--critic real` (`src/dodo_contact_wm/roto/real_critic.py`) fits the critic to the newest 256 real steps per env (TD(lambda), nothing
after a drop) instead of the imagined rollouts. One run, `real_r64_p1`: 20M steps, seed 0, 62 min.

| Run | Steps | Rotations | Return | Steps to first drop | Drops in next 32 steps: real / imagined |
|---|---|---|---|---|---|
| short_r64_p1 (no window fix, imagined critic) | 20M | 0.69 | 14.7 | 83 | 35% / 5% |
| fix_r64_p1 (window fix, imagined critic) | 8.2M | 0.17 | 16.7 | 120 | 28% / 6% |
| real_r64_p1 (window fix, real critic) | 20M | 0.53 | 10.8 | 63 | 49% / 15% |

Single checkpoints are noisy: within 15-20M steps of one run, drops per 600 steps (noise-0 envs) range from 6 to 12. Averaged over that
stretch they are 7.2 (short_r64_p1) and 8.5 (real_r64_p1). So: no improvement, and no evidence of harm either. There is no 20M
control with the window fix and the imagined critic.

**Why** (`scripts/p1_5_bootstrap.py`, real_r64_p1, 38,912 real starts, RoTO units). On real states the critic is right: 6.3 against a
real return of 5.7. But the policy is trained on imagined reward + critic at the *imagined* end state:

| Window h | Return the policy is trained on (real: 5.7) | Correlation with the real return | Really dropped, unseen by the model | Critic there (truth: 0) |
|---|---|---|---|---|
| 4 | 7.1 | 0.63 | 1% | 0.2 |
| 8 | 8.0 | 0.56 | 3% | 1.3 |
| 16 | 10.6 | 0.49 | 13% | 7.9 |
| 32 (used) | 16.0 | 0.48 | 37% | 8.5 |

At 32 steps, 37% of windows end in a state that looks fine but whose real episode is over. The critic cannot know: it is
shown a state that never happened. With the imagined-data critic (fix_r64_p1) the trained-on return is 38-41 at every h, so a
shorter window alone would not have helped there. Both parts seem needed: a real-data critic and a window that ends before
the model diverges. This measures values on a frozen policy, not gradients; whether a short window trains a better policy is
untested (LAT-52).

### The blindness is a training problem in the live loop, not a limit of the model

Even a short window is not enough with the live model: 16 steps before a drop the critic gives 2.7 on the real state but 6.9 on the state
the model predicts 8 steps ahead (safe states: about 9). The model keeps the balls together, on average even overlapping.

`scripts/p1_5_frozen_model.py` + `modal_apps/p1_5_frozen_model.py`: freeze the real_r64_p1 policy, keep training its world model (same
network, loss and window) on 2048 envs x 3 episodes of that policy only, test on rollouts from another seed (1024 episodes). The test rollouts are not
near-copies: training rollouts within a few mm of a test state are about 40 mm off 32 steps later. One seed, deterministic actions.

| 32 steps ahead, real actions replayed | Live model | +100 updates | +2100 updates (47 min) | Same, on its training data |
|---|---|---|---|---|
| Ball error, safe states | 27 mm | 4.1 mm | 3.5 mm | 2.7 mm |
| Drops foreseen | 2% | 65% | 67% | 85% |
| Critic on the predicted state, 16 steps before a drop (real state: 2.7) | 6.5 | 3.3 | 2.9 | 2.6 |

| Policy acting in the model, 32 steps | Live model | Retrained | Real |
|---|---|---|---|
| Return the policy is trained on | 16.0 | 6.2 | 5.7 |
| Goal switches per rollout | 0.89 | 0.18 | 0.14 |
| Really dropped, unseen by the model | 37% | 11% | 0 |

- Most drops are predictable, with the same deterministic MLP. Contact sensitivity can explain at most the remaining third.
- **The gain is local to the policy.** On rollouts of other runs' policies, safe-state error at 32 steps is 17 / 45 / 67 mm with the live model and
  96 / 105 / 123 mm after 2100 updates (fix_r64_p1 / short_r64_p1 / fix_r16_p4). Training on one policy alone forgets the rest.
- Likely cause in the loop, **not yet tested there**: batches are drawn evenly from the last 1000 steps, during which the policy takes
  388 updates, so only 5% of the data comes from the newest 50 steps. Candidate fix: half of each batch from the newest 50 steps, half from the whole
  buffer.

### Half of each world-model batch from the newest steps: the first clear policy gain (2026-12-15)

`--wm_recent 50`: half of each world-model batch starts among the newest 50 possible window starts, the rest from the whole
buffer (`ReplayBuffer.sample_masked(recent=...)`). Otherwise as real_r64_p1 (real-data critic, 32-step window). One run,
`recent_r64_p1`, 20M steps, seed 0, 62 min. `eval_recent.json`:

| Run | Steps to first drop | Return | Rotations | Real drops foreseen, real actions replayed | Imagined / real goal switches, next 32 steps |
|---|---|---|---|---|---|
| short_r64_p1 | 83 | 14.7 | 0.69 | 27% | 0.83 / 0.12 |
| real_r64_p1 | 63 | 10.8 | 0.53 | 39% | 0.89 / 0.15 |
| recent_r64_p1 | **209** | **26.8** | 0.21 | **70%** | 0.51 / 0.03 |

Training drops per 600 steps (noise-0 envs), at 5-10 / 10-15 / 15-20M steps: 4.3 / 4.8 / 5.6, against 11.4 / 9.9 / 8.5 for real_r64_p1.

- The policy holds the balls longer but rotates less; return is a third of PPO's (~81).
- It still exploits the model: return trained on at 32 steps 14.6 against 8.1 real (correlation 0.21). Unseen real drops fell to 10% of
  windows (from 37%), so most of the excess is now fake rotations, not missed drops.
- Late drift: from 5-10M to 15-20M steps the live share of drops foreseen falls 52% -> 45% and 32-step ball error rises 8.7 -> 12.7 mm.
- The live `model_check` now partly scores data the model just trained on; the evaluation does not.

## Shorter imagined windows: adaptive and fixed 8 steps both beat 32 (LAT-52, 2026-12-16)

Both runs: 20M steps, seed 0, replay ratio 64, real-data critic, `--wm_recent 50`. Evaluation: `outputs/p1_5/eval_window.json`.

| | recent_r64_p1 (32) | adaptive_r64_p1 | fixed8_r64_p1 |
|---|---|---|---|
| First drop (steps) | 209 | 285 | 221 |
| Return | 26.8 | 38.4 | 36.8 |
| Rotations | 0.21 | 1.11 | 1.38 |
| Drops per episode | 3.07 | 1.26 | 2.42 |
| Real drops foreseen (real actions) | 70% | 77% | 83% |
| Imagined / real switches over 32 steps | 0.51 / 0.03 | 0.14 / 0.09 | 0.36 / 0.18 |
| Critic vs real return, correlation | 0.53 | 0.80 | -0.01 |

- The adaptive classifier rarely fires: mean window 29-30 of 32 steps, label rate about 2%. The gain comes from cutting the few
  rollouts that leave reality.
- Fixed 8 rotates most and has the lowest model error in training (3.8 mm after 32 steps at 15-20M), but drops more. Its critic is
  uncorrelated with the real return; not yet explained.
- Decision: adaptive window as the default; fixed 8 kept as the baseline. One seed each, so the choice between the two is provisional.
  The gain over the 32-step window is not.
