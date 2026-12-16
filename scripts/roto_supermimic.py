"""SuperMimic (M0) on RoTO's Shadow Baoding: the full loop (LAT-51; runs inside the RoTO image).

Each iteration steps the simulator once with the current policy and stores the transition. Every
few iterations (``--replay_ratio``, SuperMimic's rule: trained frames per collected step) the
world model gets 10 gradient steps and the policy ``--policy_batches`` steps of 32-step BPTT
through it, with a critic for the tail.

Differences from SuperMimic (5fb9229): 33-frame world-model windows instead of 8 (LAT-50), which may
run into a drop, with the true final state as a target and the steps after it masked (LAT-51); env i
gets Gaussian action noise of std NOISE_STDS[i % 4] (SuperMimic has none); actor and critic are
plain MLPs on the normalised full state, with a tanh on the actions. ``--policy_horizon`` sets the imagined rollout length, and ``--adaptive`` ends each rollout where a
classifier says the model has diverged (LAT-52). ``--wm_recent`` draws half of each
world-model batch from the newest steps (LAT-51). ``--critic real`` fits the critic
to the newest ``--critic_recent`` real steps instead of the imagined rollouts (LAT-51).

Writes metrics.jsonl (one line per ``--log_every`` iterations) and checkpoint.pt to --out.
"Switches" are goal switches per 600 steps, summed across drops. RoTO's rotations per episode are
zeroed at every drop: ``rotations_since_drop`` is that counter, and scripts/roto_supermimic_eval.py
follows RoTO's protocol. The noise-0 envs give the deterministic policy's values.
"""

import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--steps_M", type=float, required=True, help="simulator env steps, in millions")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--window", type=int, default=33)
parser.add_argument("--replay_ratio", type=float, default=16.0)
parser.add_argument("--policy_batches", type=int, default=1)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--critic", choices=["imagined", "real"], default="imagined")
parser.add_argument("--policy_horizon", type=int, default=32, help="imagined steps per policy rollout")
parser.add_argument("--adaptive", action="store_true", help="stop imagined rollouts where the model diverged (needs --critic real)")
parser.add_argument("--critic_recent", type=int, default=256, help="real steps per env the real critic is fitted to")
parser.add_argument("--wm_recent", type=int, default=0, help="if > 0, half of each world-model batch starts in the newest this many steps")
parser.add_argument("--log_every", type=int, default=100)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.video = False
sys.argv = sys.argv[:1]
simulation_app = AppLauncher(args).app

import logging  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from common_utils import (  # noqa: E402
  LOG_PATH,
  load_hand_task_agent_cfg,
  make_env,
  register_hand_task_to_hydra,
  resolve_gym_env_id,
  set_seed,
  update_env_cfg,
)
from isaaclab.utils import update_dict  # noqa: E402
from multimodal_rl.tools.writer import Writer  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from dodo_contact_wm.roto import baoding as B  # noqa: E402
from dodo_contact_wm.roto.adaptive_window import AdaptiveWindowPolicyLearner  # noqa: E402
from dodo_contact_wm.roto.baoding_wm_env import BaodingWMEnv, StateMLP  # noqa: E402
from dodo_contact_wm.roto.real_critic import RealCriticPolicyLearner  # noqa: E402
from dodo_contact_wm.supermimic.learners.policy_learner import (  # noqa: E402
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
)
from dodo_contact_wm.supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg  # noqa: E402
from dodo_contact_wm.supermimic.models import Dynamics  # noqa: E402
from dodo_contact_wm.supermimic.replay_buffer import FieldSpec, ReplayBuffer  # noqa: E402

log = logging.getLogger("roto_supermimic")
NOISE_STDS = (0.0, 0.05, 0.1, 0.2)
NUM_ACTIONS = 20
EPISODE = 600
ERROR_HORIZONS = (1, 8, 32)
CRITIC_WINDOW = 32  # real steps per window the real critic is fitted to, whatever the policy horizon


def make_raw_env():
  args.task, args.robot = "Baoding", "shadow"
  args.gym_env_id = resolve_gym_env_id(args.task, args.robot)
  env_cfg, agent_cfg = register_hand_task_to_hydra(args.task, args.robot, "default_cfg")
  agent_cfg = update_dict(agent_cfg, load_hand_task_agent_cfg(args.task, args.robot, "rl_only_pt"))
  agent_cfg["seed"] = args.seed
  agent_cfg["log_path"] = LOG_PATH
  agent_cfg["experiment"]["video_dir"] = None
  env_cfg = update_env_cfg(args, env_cfg, agent_cfg)
  env_cfg.num_eval_envs = 0
  return make_env(agent_cfg, env_cfg, Writer(agent_cfg, play=True), args).unwrapped


@torch.no_grad()
def model_check(dyn: Dynamics, buf: ReplayBuffer) -> dict[str, float]:
  """Replays the newest steps of the policy's own data, hardly trained on yet, through the model.

  Ball error in mm over the steps up to and including a drop, and the share of real drops (balls
  past RoTO's limits) that the model also has by then.
  """
  H = max(ERROR_HORIZONS)
  slots = (buf._step - H + torch.arange(H, device=buf.device)) % buf.buffer_size
  w = buf._storage[:, slots]
  aux, rep = w["state"][:, 0, : B.AUX_DIM], w["state"][:, 0, B.AUX_DIM :]
  alive = torch.ones(len(w), dtype=torch.bool, device=buf.device)
  foreseen, drops, caught, out = torch.zeros_like(alive), 0, 0, {}
  for k in range(H):
    aux, rep = dyn(rep, w["action"][:, k], aux, w["sim_ctx"][:, 0])
    pred, real = torch.cat([aux, rep], -1), w["next_state"][:, k]
    foreseen |= B.baoding_term_prob(pred, 0.01) > 0.5
    dropped = alive & w["terminated"][:, k]
    drops, caught = drops + dropped.sum().item(), caught + (dropped & foreseen).sum().item()
    if k + 1 in ERROR_HORIZONS:
      e = (pred - real)[alive][:, B.BALL_POS].unflatten(-1, (2, 3))
      out[f"h{k + 1}"] = 1000 * e.norm(dim=-1).mean().item()
    alive &= ~(w["terminated"] | w["truncated"])[:, k]
  return {**out, "drops": drops, "drops_foreseen": caught / max(drops, 1),
          "false_drops": (foreseen & alive).sum().item() / max(alive.sum().item(), 1)}


@torch.no_grad()
def critic_check(critic: StateMLP, buf: ReplayBuffer, gamma: float, steps: int = 400, starts: int = 100) -> dict[str, float]:
  """Critic against the real discounted return to the first drop, in RoTO units, on the noise-0 envs.

  Uses the first ``starts`` of the newest ``steps`` steps, so the return is cut off after 300 steps or more.
  """
  if buf.num_transitions < steps:
    return {}
  slots = (buf._step - steps + torch.arange(steps, device=buf.device)) % buf.buffer_size
  w = buf._storage[:: len(NOISE_STDS)][:, slots]
  reward = B.baoding_reward(torch.cat([w["state"][..., : B.AUX_DIM], w["next_state"][..., B.AUX_DIM :]], -1))
  ret, to_drop = torch.zeros_like(reward), torch.full_like(reward, 1e6)
  g, c = torch.zeros_like(reward[:, 0]), torch.full_like(reward[:, 0], 1e6)
  for t in reversed(range(steps)):
    g = reward[:, t] + gamma * g * ~(w["terminated"] | w["truncated"])[:, t]
    c = torch.where(w["terminated"][:, t], 1.0, c + 1)
    ret[:, t], to_drop[:, t] = g, c
  critic.eval()
  v, ret, to_drop = critic(w["state"][:, :starts]).squeeze(-1) / B.DT, ret[:, :starts], to_drop[:, :starts]
  near = to_drop == 16
  return {"real": ret.mean().item(), "critic": v.mean().item(),
          "corr": torch.corrcoef(torch.stack([v.flatten(), ret.flatten()]))[0, 1].item(),
          "real_16_before_drop": ret[near].mean().item(), "critic_16_before_drop": v[near].mean().item()}


def record_final_states(env) -> torch.Tensor:
  """Makes ``env`` write each env's full state to the returned (N, D) tensor just before resetting it."""
  final = torch.zeros_like(B.read_full_state(env))
  reset_idx = env._reset_idx

  def recording_reset_idx(env_ids):
    final[env_ids] = B.read_full_state(env)[env_ids]
    reset_idx(env_ids)

  env._reset_idx = recording_reset_idx
  return final


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
  logging.getLogger().setLevel(logging.INFO)
  out = Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  set_seed(args.seed)
  env = make_raw_env()
  N, device = env.num_envs, str(env.device)
  assert env.robot.num_joints == B.SHADOW_NUM_JOINTS and env.max_episode_length == EPISODE
  log.info("torch %s, %d envs on %s", torch.__version__, N, device)

  rep = B.BaodingRepresentation().to(device)
  D = rep.full_state_dim
  dyn = Dynamics(rep, NUM_ACTIONS, 1, torch.ones(NUM_ACTIONS), torch.zeros(NUM_ACTIONS), (2048, 2048, 2048)).to(device)
  actor = StateMLP(D, (2048, 1024, 512, 256), NUM_ACTIONS, squash=True).to(device)
  critic = StateMLP(D, (256, 128), 1, squash=False).to(device)
  wm_cfg = WorldModelLearnerCfg(horizon=args.window)
  pi_cfg = ActorCriticPolicyLearnerCfg(num_batches=args.policy_batches, horizon=args.policy_horizon)
  wm_env = BaodingWMEnv(dyn, rep)
  wm_env.step, wm_env.reset = torch.compile(wm_env.step), torch.compile(wm_env.reset)
  wm_learner = WorldModelLearner(dyn, rep, wm_cfg, device=device)
  assert not args.adaptive or args.critic == "real"
  if args.adaptive:
    pi_learner = AdaptiveWindowPolicyLearner(actor, critic, wm_env, pi_cfg, device=device, state_dim=D, num_actions=NUM_ACTIONS)
  else:
    learner_cls = RealCriticPolicyLearner if args.critic == "real" else ActorCriticPolicyLearner
    pi_learner = learner_cls(actor, critic, wm_env, pi_cfg, device=device)

  flag = FieldSpec(dtype=torch.bool)
  buf = ReplayBuffer({"state": FieldSpec(D), "next_state": FieldSpec(D), "action": FieldSpec(NUM_ACTIONS), "intended_action": FieldSpec(NUM_ACTIONS),
                      "sim_ctx": FieldSpec(1), "terminated": flag, "truncated": flag},
                     buffer_size=args.buffer_steps, num_envs=N, device=device)
  stds = torch.tensor(NOISE_STDS, device=device)[torch.arange(N, device=device) % len(NOISE_STDS)][:, None]
  zero_ctx = torch.zeros(N, 1, device=device)
  rounds_per_iter = args.replay_ratio * N / (wm_cfg.num_batches * wm_cfg.batch_size * wm_cfg.horizon)
  iters = int(args.steps_M * 1e6 / N)
  log.info("%d iterations, %.3f training rounds per iteration", iters, rounds_per_iter)

  def wm_batch() -> TensorDict:
    if not args.wm_recent:
      return buf.sample_masked(wm_cfg.horizon, wm_cfg.batch_size)
    half = wm_cfg.batch_size // 2
    return torch.cat([buf.sample_masked(wm_cfg.horizon, half), buf.sample_masked(wm_cfg.horizon, half, args.wm_recent)])

  env.reset()
  final_state = record_final_states(env)
  env.episode_length_buf = torch.randint_like(env.episode_length_buf, EPISODE)  # spread the time-outs
  t_start, due, rounds, losses = time.time(), 0.0, 0, {}
  t = {"sim": 0.0, "wm": 0.0, "policy": 0.0}
  stat = torch.zeros(3, N, device=device)  # reward, goal switches, terminations since the last log
  with open(out / "metrics.jsonl", "w") as f:
    for it in range(1, iters + 1):
      t0 = time.time()
      with torch.inference_mode():
        state = B.read_full_state(env)
        actor.eval()
        mean = actor(state)
        action = (mean + stds * torch.randn_like(mean)).clamp(-1, 1)
        _, reward, terminated, truncated, extras = env.step(action)
        done = terminated | truncated
        truncated = truncated & ~terminated
        next_state = torch.where(done[:, None], final_state, B.read_full_state(env))
        buf.insert(TensorDict({"state": state, "next_state": next_state, "action": action, "intended_action": mean, "sim_ctx": zero_ctx,
                               "terminated": terminated, "truncated": truncated}, batch_size=[N]))
        stat += torch.stack([reward, (reward > 5).float(), terminated.float()])
      state, action = state.clone(), action.clone()
      wm_learner.update_normalization(state, action)
      with torch.no_grad():
        for m in (actor, critic):
          m.train()
          m.normalizer.update(state)
      torch.cuda.synchronize()
      t["sim"] += time.time() - t0

      if buf.num_transitions >= 2 * args.window:
        due += rounds_per_iter
      while due >= 1:
        due -= 1
        rounds += 1
        t0 = time.time()
        wm = wm_learner.update([wm_batch() for _ in range(wm_cfg.num_batches)])
        torch.cuda.synchronize()
        t1 = time.time()
        if args.critic == "real":
          for _ in range(pi_cfg.num_batches):
            losses["Critic/loss"] = pi_learner.fit_critic(buf.sample_recent(CRITIC_WINDOW, pi_cfg.batch_size, args.critic_recent))
        if args.adaptive:
          losses.update(pi_learner.fit_divergence(buf.sample_masked(wm_cfg.horizon, wm_cfg.batch_size, args.wm_recent or None)))
        pi = pi_learner.update([buf.sample(1, pi_cfg.batch_size).squeeze(1) for _ in range(pi_cfg.num_batches)])
        torch.cuda.synchronize()
        t["wm"] += t1 - t0
        t["policy"] += time.time() - t1
        losses = {**losses, **wm, **pi}

      if it % args.log_every == 0:
        groups = stat.unflatten(1, (N // len(NOISE_STDS), len(NOISE_STDS))).mean(1) / args.log_every  # (3, noise)
        dyn.eval()
        row = {"iter": it, "steps_M": it * N / 1e6, "wall_s": time.time() - t_start, "rounds": rounds,
               "time_s": t, "reward_per_step": groups[0].tolist(), "switches_per_600": (EPISODE * groups[1]).tolist(),
               "drops_per_600": (EPISODE * groups[2]).tolist(), "model_check": model_check(dyn, buf), "critic_check": critic_check(critic, buf, pi_cfg.gamma),
               "rotations_since_drop": extras["counters"]["num_rotations"][:: len(NOISE_STDS)].mean().item(),
               "final_state_is_drop": (B.baoding_term_prob(next_state[terminated], 1e-6) > 0.5).float().mean().item(),
               "action_abs_mean": mean.abs().mean().item(), "gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
               **{k: v.item() for k, v in losses.items()}}
        f.write(json.dumps(row) + "\n")
        f.flush()
        log.info("%s", json.dumps(row))
        stat.zero_()
        t = dict.fromkeys(t, 0.0)
      if it % 2000 == 0 or it == iters:
        torch.save({"iter": it, "args": vars(args), "dynamics": dyn.state_dict(), "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                    **({"classifier": pi_learner.classifier.state_dict()} if args.adaptive else {})}, out / "checkpoint.pt")
  (out / "finished").touch()
  logging.shutdown()
  os._exit(0)  # simulation_app.close() hangs (see roto_train_bench.py)


if __name__ == "__main__":
  main()
