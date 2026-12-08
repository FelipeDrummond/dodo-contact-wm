"""Short RoTO PPO training run for throughput measurement (runs inside the RoTO image).

Same as RoTO's scripts/train.py for Bounce/Baoding, except:
- the step budget comes from ``--max_steps_M`` (train.py forwards extra args to sys.argv
  for Hydra, but never calls a Hydra main, so overrides like
  ``agent.trainer.max_global_timesteps_M=...`` are silently ignored);
- wandb is off (``experiment.wandb = 0``);
- TensorBoard flushes every 10 s, so a run killed by the caller's timeout keeps its scalars;
- ``main()`` runs once (train.py calls it twice);
- it exits with ``os._exit(0)`` after training: ``simulation_app.close()`` hung for >150 s
  on a Modal L4 (Isaac Sim 5.1) after a finished run.
It prints wall-clock markers ``BENCH <name> <seconds since start>`` for startup timing.

Run from /opt/roto/scripts:
  python roto_train_bench.py --task Baoding --robot shadow --agent_cfg rl_only_pt \
    --num_envs 4096 --seed 0 --max_steps_M 20 --headless
"""

import argparse
import functools
import os
import sys
import time

T0 = time.time()

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--robot", default=None)
parser.add_argument("--agent_cfg", required=True)
parser.add_argument("--num_envs", type=int, required=True)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max_steps_M", type=float, required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.video = False
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app
print(f"BENCH kit_ready {time.time() - T0:.1f}", flush=True)

import multimodal_rl.tools.writer as mrl_writer  # noqa: E402
from common_utils import (  # noqa: E402
  LOG_PATH,
  load_hand_task_agent_cfg,
  make_env,
  register_hand_task_to_hydra,
  resolve_gym_env_id,
  train_one_seed,
  update_env_cfg,
)
from isaaclab.utils import update_dict  # noqa: E402

mrl_writer.SummaryWriter = functools.partial(mrl_writer.SummaryWriter, flush_secs=10)


def main() -> None:
  args_cli.gym_env_id = resolve_gym_env_id(args_cli.task, args_cli.robot)
  env_cfg, agent_cfg = register_hand_task_to_hydra(args_cli.task, args_cli.robot, "default_cfg")
  agent_cfg = update_dict(
    agent_cfg, load_hand_task_agent_cfg(args_cli.task, args_cli.robot, args_cli.agent_cfg)
  )
  agent_cfg["trainer"]["max_global_timesteps_M"] = args_cli.max_steps_M
  agent_cfg["experiment"]["wandb"] = 0
  agent_cfg["log_path"] = LOG_PATH
  agent_cfg["experiment"]["video_dir"] = None
  writer = mrl_writer.Writer(agent_cfg)
  env_cfg = update_env_cfg(args_cli, env_cfg, agent_cfg)
  env = make_env(agent_cfg, env_cfg, writer, args_cli)
  print(f"BENCH env_ready {time.time() - T0:.1f}", flush=True)
  train_one_seed(args_cli, env, agent_cfg=agent_cfg, env_cfg=env_cfg, writer=writer, seed=args_cli.seed)
  print(f"BENCH train_done {time.time() - T0:.1f}", flush=True)
  writer.tb_writer.close()


if __name__ == "__main__":
  main()
  sys.stdout.flush()
  os._exit(0)
