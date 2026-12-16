"""Evaluate scripts/roto_supermimic.py checkpoints with RoTO's protocol (LAT-51; runs inside the RoTO image).

As scripts/roto_eval.py: deterministic actions, windows of 599 steps from a full reset, return up to
the first done, and ``num_rotations`` (RoTO's counter, zeroed at every drop) at the end of the window.
Also compares, from the same states, the next 32 real steps with the world model's imagination: with the
policy acting on imagined states, and replaying the real actions. ``sampled_frac`` is the share of steps
that can appear in a done-free training window of 33 and 8 frames. ``--record_dir`` also saves the
rollouts, (episodes, steps, envs, ...), for offline analysis (scripts/p1_5_divergence.py).
"""

import argparse
import json
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoints", nargs="+", required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--seed", type=int, default=1000)
parser.add_argument("--out", required=True)
parser.add_argument("--record_dir", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.video = False
sys.argv = sys.argv[:1]
simulation_app = AppLauncher(args).app

import logging  # noqa: E402
import os  # noqa: E402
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
from dodo_contact_wm.supermimic.models import Dynamics  # noqa: E402

log = logging.getLogger("roto_supermimic_eval")
H = 32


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


def imagine(wm_env: BaodingWMEnv, act, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Goal switches before the first drop, and whether a drop occurs, in H imagined steps. Both (N,).

  ``act(k, obs)`` gives step k's actions (N, 20).
  """
  obs = wm_env.reset(TensorDict({"state": state, "sim_ctx": state.new_zeros(len(state), 1)}, batch_size=[len(state)]))
  switches, dropped = torch.zeros(len(state), device=state.device), torch.zeros(len(state), dtype=torch.bool, device=state.device)
  for k in range(H):
    obs, reward, term_prob = wm_env.step(act(k, obs))
    switches += (reward / wm_env.representation.dt > 5) & ~dropped
    dropped |= term_prob > 0.5
  return switches, dropped


def evaluate(env, path: str, final: torch.Tensor) -> dict:
  ckpt = torch.load(path, map_location=env.device, weights_only=False)
  rep = B.BaodingRepresentation().to(env.device)
  D = rep.full_state_dim
  dyn = Dynamics(rep, 20, 1, torch.ones(20), torch.zeros(20), (2048, 2048, 2048)).to(env.device)
  actor = StateMLP(D, (2048, 1024, 512, 256), 20, squash=True).to(env.device)
  dyn.load_state_dict(ckpt["dynamics"])
  actor.load_state_dict(ckpt["actor"])
  dyn.eval()
  actor.eval()
  wm_env = BaodingWMEnv(dyn, rep)
  N, steps = env.num_envs, env.max_episode_length - 1
  windows, pairs, lives, record = [], [], [], []
  for _ in range(args.episodes):
    env.reset()
    ret, switches, life = (torch.zeros(N, device=env.device) for _ in range(3))
    alive = torch.ones(N, dtype=torch.bool, device=env.device)
    drops = 0.0
    age = torch.zeros(N, device=env.device)
    for k in range(steps):
      state = B.read_full_state(env)
      if k % H == 0 and k + H <= steps:
        start, actions = state, []
        re_switches, re_dropped = torch.zeros(N, device=env.device), torch.zeros(N, dtype=torch.bool, device=env.device)
      _, reward, terminated, truncated, extras = env.step(action := actor(state))
      actions.append(action)
      if args.record_dir:
        done = (terminated | truncated)[:, None]
        frame = {"state": state, "action": action, "next_state": torch.where(done, final, B.read_full_state(env)),
                 "terminated": terminated, "truncated": truncated & ~terminated}
        record.append({k: v.cpu() for k, v in frame.items()})
      age += 1
      lives.append(age[terminated | truncated])
      age = age * ~(terminated | truncated)
      hit = reward > 5
      re_switches += hit & ~re_dropped
      re_dropped |= terminated
      if k % H == H - 1:
        im_switches, im_dropped = imagine(wm_env, lambda _, obs: actor(obs), start)
        op_switches, op_dropped = imagine(wm_env, lambda j, _: actions[j], start)  # valid up to the real drop
        pairs.append(torch.stack([re_switches, im_switches, re_dropped.float(), im_dropped.float(), op_switches, op_dropped.float()]))
      ret += reward * alive
      switches += hit & alive
      life += alive
      alive &= ~(terminated | truncated)
      drops += terminated.float().mean().item()
    windows.append({"num_rotations": extras["counters"]["num_rotations"].mean().item(), "mean_return": ret.mean().item(),
                    "switches_first_life": switches.mean().item(), "switches_first_life_max": switches.max().item(),
                    "first_life_steps": life.mean().item(), "no_drop_frac": (life >= steps - 1).float().mean().item(),
                    "drops": drops})
  if args.record_dir:
    Path(args.record_dir).mkdir(parents=True, exist_ok=True)
    torch.save({k: torch.stack([r[k] for r in record]).unflatten(0, (args.episodes, steps)) for k in record[0]},
               Path(args.record_dir) / f"{Path(path).parent.name}.pt")
  lives = torch.cat(lives)
  re_s, im_s, re_d, im_d, op_s, op_d = torch.stack(pairs, 1).flatten(1)
  return {"windows": windows, f"next_{H}_steps": {
    "real_switches": re_s.mean().item(), "imagined_switches": im_s.mean().item(),
    "real_drop_frac": re_d.mean().item(), "imagined_drop_frac": im_d.mean().item(),
    "real_drops_foreseen": (im_d * re_d).sum().item() / max(re_d.sum().item(), 1),
    "imagined_drops_real": (im_d * re_d).sum().item() / max(im_d.sum().item(), 1),
    "real_drops_foreseen_real_actions": (op_d * re_d).sum().item() / max(re_d.sum().item(), 1),
    "switches_real_actions_no_drop": [(x * (1 - re_d)).sum().item() / max((1 - re_d).sum().item(), 1) for x in (re_s, op_s)]},
    "life_steps_quantiles": torch.quantile(lives, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9], device=lives.device)).tolist(),
    "sampled_frac": {L: (lives * (lives >= L)).sum().item() / lives.sum().item() for L in (33, 8)},
    "lives_sampled_frac": {L: (lives >= L).float().mean().item() for L in (33, 8)}}


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
  logging.getLogger().setLevel(logging.INFO)
  set_seed(args.seed)
  env = make_raw_env()
  final = torch.zeros(env.num_envs, B.BaodingRepresentation().full_state_dim, device=env.device)
  reset_idx = env._reset_idx

  def recording_reset_idx(env_ids):  # the true final state, before Isaac Lab resets done envs inside step()
    final[env_ids] = B.read_full_state(env)[env_ids]
    reset_idx(env_ids)

  env._reset_idx = recording_reset_idx
  results = {}
  with torch.inference_mode():
    for path in args.checkpoints:
      results[path] = evaluate(env, path, final)
      log.info("%s %s", path, json.dumps(results[path]))
  with open(args.out, "w") as f:
    json.dump(results, f, indent=1)
  logging.shutdown()
  os._exit(0)  # simulation_app.close() hangs (see roto_train_bench.py)


if __name__ == "__main__":
  main()
