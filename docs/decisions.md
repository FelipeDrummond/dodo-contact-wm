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
