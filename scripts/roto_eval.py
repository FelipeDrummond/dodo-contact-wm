"""Evaluate a RoTO checkpoint for a fixed number of episodes (runs inside the RoTO image).

Same setup as RoTO's scripts/play.py (env, models, PPO agent, deterministic actions),
but stops after ``--episodes`` evaluation windows and records, per window, the mean
return and ``num_rotations``: the env's counter read just before the reset, averaged
over envs, as multimodal_rl's trainer logs it.

Run from /opt/roto/scripts (it imports RoTO's common_utils):
  python roto_eval.py --task Baoding --robot shadow --agent_cfg rl_only_pt \
    --checkpoint ckpt.pt --headless --num_envs 512 --episodes 3 --out result.json
"""

import argparse
import json
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--robot", default=None)
parser.add_argument("--agent_cfg", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.video = False
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import logging  # noqa: E402

import torch  # noqa: E402
from common_utils import (  # noqa: E402
  LOG_PATH,
  load_hand_task_agent_cfg,
  make_env,
  make_models,
  register_hand_task_to_hydra,
  resolve_gym_env_id,
  set_seed,
  update_env_cfg,
)
from isaaclab.utils import update_dict  # noqa: E402

from multimodal_rl.rl.ppo import PPO, PPO_DEFAULT_CONFIG  # noqa: E402
from multimodal_rl.tools.writer import Writer  # noqa: E402

log = logging.getLogger("roto_eval")


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  args_cli.gym_env_id = resolve_gym_env_id(args_cli.task, args_cli.robot)
  env_cfg, agent_cfg = register_hand_task_to_hydra(args_cli.task, args_cli.robot, "default_cfg")
  agent_cfg = update_dict(
    agent_cfg, load_hand_task_agent_cfg(args_cli.task, args_cli.robot, args_cli.agent_cfg)
  )
  agent_cfg["seed"] = args_cli.seed
  set_seed(args_cli.seed)
  agent_cfg["log_path"] = LOG_PATH
  agent_cfg["experiment"]["video_dir"] = None
  env_cfg = update_env_cfg(args_cli, env_cfg, agent_cfg)
  writer = Writer(agent_cfg, play=True)
  env_cfg.num_eval_envs = 0
  env = make_env(agent_cfg, env_cfg, writer, args_cli)

  dtype = torch.float32
  policy, value, encoder, value_preprocessor = make_models(env, env_cfg, agent_cfg, dtype)
  ppo_cfg = PPO_DEFAULT_CONFIG.copy()
  ppo_cfg.update(agent_cfg["agent"])
  agent = PPO(encoder, policy, value, value_preprocessor, memory=None, cfg=ppo_cfg,
              observation_space=env.observation_space, action_space=env.action_space,
              device=env.device, writer=writer, ssl_task=None, dtype=dtype,
              debug=agent_cfg["experiment"]["debug"])
  agent.load(args_cli.checkpoint)
  log.info("loaded %s", args_cli.checkpoint)

  ep_length = env.env.unwrapped.max_episode_length - 1
  windows = []
  # Everything under inference mode, as in play.py: env tensors created while stepping
  # are inference tensors, and a reset outside it cannot write to them.
  with torch.inference_mode():
    states, infos = env.reset(hard=True)
    for ep in range(args_cli.episodes):
      returns = torch.zeros(env.num_envs, 1, device=env.device)
      mask = torch.ones(env.num_envs, 1, device=env.device)
      for _ in range(ep_length):
        actions, _, _ = agent.policy.act(encoder(states), deterministic=True)
        states, rewards, terminated, truncated, infos = env.step(actions)
        returns += rewards * mask
        mask *= 1 - torch.logical_or(terminated, truncated).float()
      rot = infos["counters"]["num_rotations"].float()
      w = {"mean_return": returns.mean().item(), "num_rotations": rot.mean().item(),
           "num_rotations_max": rot.max().item(), "alive_frac": mask.mean().item()}
      log.info("window %d: %s", ep, w)
      windows.append(w)
      states, infos = env.reset(hard=True)

  with open(args_cli.out, "w") as f:
    json.dump({"args": {k: v for k, v in vars(args_cli).items() if isinstance(v, (str, int, float, bool, type(None)))},
               "ep_length": ep_length, "windows": windows}, f, indent=1)
  env.close()


if __name__ == "__main__":
  main()
