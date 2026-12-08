"""P0.1 (LAT-34): run Isaac Lab headless on a Modal GPU.

Builds an image with Isaac Sim 5.1.0 + Isaac Lab 2.3.2, then steps the stock
Cartpole task with random actions.
Image: dodo_contact_wm.modal_images.isaac_image.

  uv run modal run modal_apps/isaac_smoke.py                # default GPU (L4)
  uv run modal run modal_apps/isaac_smoke.py --gpu L40S --num-envs 4096
"""

import modal

from dodo_contact_wm.modal_images import isaac_image

app = modal.App("isaac-smoke", image=isaac_image.add_local_python_source("dodo_contact_wm"))


@app.function(gpu="L4", timeout=1800)
def smoke(num_envs: int, steps: int) -> dict:
  import logging
  import subprocess
  import time

  t_start = time.perf_counter()
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  log = logging.getLogger("smoke")
  log.info(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)

  from isaaclab.app import AppLauncher

  app_launcher = AppLauncher(headless=True)
  app_launcher.app  # keep the Kit app alive; its close() can exit the process
  t_app = time.perf_counter() - t_start
  log.info("Kit app up in %.1f s", t_app)

  import gymnasium as gym
  import torch

  import isaaclab_tasks  # noqa: F401  registers Isaac-* envs
  from isaaclab_tasks.utils import parse_env_cfg

  task = "Isaac-Cartpole-Direct-v0"
  env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=num_envs)
  env = gym.make(task, cfg=env_cfg)
  obs, _ = env.reset(seed=0)
  log.info("obs shapes %s", {k: tuple(v.shape) for k, v in obs.items()})

  act_dim = env.action_space.shape[-1]
  torch.manual_seed(0)
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  for k in range(steps):
    a = 2 * torch.rand(num_envs, act_dim, device="cuda:0") - 1
    obs, rew, term, trunc, _ = env.step(a)
    if not torch.isfinite(obs["policy"]).all():
      raise RuntimeError(f"non-finite obs at step {k}")
  torch.cuda.synchronize()
  wall = time.perf_counter() - t0

  out = {
    "task": task,
    "num_envs": num_envs,
    "steps": steps,
    "kit_startup_s": round(t_app, 1),
    "step_wall_s": round(wall, 2),
    "env_steps_per_s": round(num_envs * steps / wall),
    "gpu": torch.cuda.get_device_name(0),
  }
  log.info("result %s", out)
  env.close()
  return out


@app.local_entrypoint()
def main(gpu: str = "L4", num_envs: int = 1024, steps: int = 500):
  print(smoke.with_options(gpu=gpu).remote(num_envs, steps))
