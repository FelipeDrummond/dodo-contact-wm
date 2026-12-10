"""SuperMimic (M0) on RoTO's Shadow Baoding: the full loop (LAT-51; runs inside the RoTO image).

Each iteration steps the simulator once with the current policy and stores the transition. Every
few iterations (``--replay_ratio``, SuperMimic's rule: trained frames per collected step) the
world model gets 10 gradient steps and the policy ``--policy_batches`` steps of 32-step BPTT
through it, with a critic for the tail.

Differences from SuperMimic (5fb9229): 33-frame world-model windows instead of 8 (LAT-50); env i
gets Gaussian action noise of std NOISE_STDS[i % 4] (SuperMimic has none); actor and critic are
plain MLPs on the normalised full state, with a tanh on the actions.

Writes metrics.jsonl (one line per ``--log_every`` iterations) and checkpoint.pt to --out.
"Switches" are goal switches per 600 steps, RoTO's rotations per episode; the noise-0 envs give
the deterministic policy's value.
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
from dodo_contact_wm.roto.baoding_wm_env import BaodingWMEnv, StateMLP  # noqa: E402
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
def model_error_mm(dyn: Dynamics, buf: ReplayBuffer) -> dict[str, float]:
  """Open-loop ball error on the newest steps of the policy's own data, hardly trained on yet."""
  H = max(ERROR_HORIZONS)
  slots = (buf._step - H - 1 + torch.arange(H + 1, device=buf.device)) % buf.buffer_size
  w = buf._storage[:, slots]
  w = w[~(w["terminated"] | w["truncated"])[:, :-1].any(1)]
  rep, aux, out = w["state"][:, 0, B.AUX_DIM :], w["state"][:, 0, : B.AUX_DIM], {"n": w.shape[0]}
  for k in range(H):
    aux, rep = dyn(rep, w["action"][:, k], aux, w["sim_ctx"][:, 0])
    if k + 1 in ERROR_HORIZONS:
      e = (torch.cat([aux, rep], -1) - w["state"][:, k + 1])[:, B.BALL_POS].unflatten(-1, (2, 3))
      out[f"h{k + 1}"] = 1000 * e.norm(dim=-1).mean().item()
  return out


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
  pi_cfg = ActorCriticPolicyLearnerCfg(num_batches=args.policy_batches)
  wm_env = BaodingWMEnv(dyn, rep)
  wm_env.step, wm_env.reset = torch.compile(wm_env.step), torch.compile(wm_env.reset)
  wm_learner = WorldModelLearner(dyn, rep, wm_cfg, device=device)
  pi_learner = ActorCriticPolicyLearner(actor, critic, wm_env, pi_cfg, device=device)

  flag = FieldSpec(dtype=torch.bool)
  buf = ReplayBuffer({"state": FieldSpec(D), "action": FieldSpec(NUM_ACTIONS), "intended_action": FieldSpec(NUM_ACTIONS),
                      "sim_ctx": FieldSpec(1), "terminated": flag, "truncated": flag},
                     buffer_size=args.buffer_steps, num_envs=N, device=device)
  stds = torch.tensor(NOISE_STDS, device=device)[torch.arange(N, device=device) % len(NOISE_STDS)][:, None]
  zero_ctx = torch.zeros(N, 1, device=device)
  rounds_per_iter = args.replay_ratio * N / (wm_cfg.num_batches * wm_cfg.batch_size * wm_cfg.horizon)
  iters = int(args.steps_M * 1e6 / N)
  log.info("%d iterations, %.3f training rounds per iteration", iters, rounds_per_iter)

  env.reset()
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
        _, reward, terminated, truncated, _ = env.step(action)
        truncated = truncated & ~terminated
        buf.insert(TensorDict({"state": state, "action": action, "intended_action": mean, "sim_ctx": zero_ctx,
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
        wm = wm_learner.update([buf.sample(wm_cfg.horizon, wm_cfg.batch_size) for _ in range(wm_cfg.num_batches)])
        torch.cuda.synchronize()
        t1 = time.time()
        pi = pi_learner.update([buf.sample(1, pi_cfg.batch_size).squeeze(1) for _ in range(pi_cfg.num_batches)])
        torch.cuda.synchronize()
        t["wm"] += t1 - t0
        t["policy"] += time.time() - t1
        losses = {**wm, **pi}

      if it % args.log_every == 0:
        groups = stat.unflatten(1, (N // len(NOISE_STDS), len(NOISE_STDS))).mean(1) / args.log_every  # (3, noise)
        dyn.eval()
        row = {"iter": it, "steps_M": it * N / 1e6, "wall_s": time.time() - t_start, "rounds": rounds,
               "time_s": t, "reward_per_step": groups[0].tolist(), "switches_per_600": (EPISODE * groups[1]).tolist(),
               "drops_per_600": (EPISODE * groups[2]).tolist(), "model_error_mm": model_error_mm(dyn, buf),
               "action_abs_mean": mean.abs().mean().item(), "gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
               **{k: v.item() for k, v in losses.items()}}
        f.write(json.dumps(row) + "\n")
        f.flush()
        log.info("%s", json.dumps(row))
        stat.zero_()
        t = dict.fromkeys(t, 0.0)
      if it % 2000 == 0 or it == iters:
        torch.save({"iter": it, "args": vars(args), "dynamics": dyn.state_dict(), "actor": actor.state_dict(),
                    "critic": critic.state_dict()}, out / "checkpoint.pt")
  (out / "finished").touch()
  logging.shutdown()
  os._exit(0)  # simulation_app.close() hangs (see roto_train_bench.py)


if __name__ == "__main__":
  main()
