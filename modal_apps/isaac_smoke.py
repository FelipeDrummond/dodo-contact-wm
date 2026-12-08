"""P0.1 (LAT-34): run Isaac Lab headless on a Modal GPU.

Builds an image with Isaac Sim 5.1.0 + Isaac Lab 2.3.2, then steps the stock
Cartpole task with random actions.

RoTO's environment.yml pins Isaac Sim 4.5 / Isaac Lab 2.1, but those need
Python 3.10, which Modal's image builder no longer accepts. 5.1 / 2.3 need
Python 3.11 and keep the isaaclab 2.x API RoTO uses.

  uv run modal run modal_apps/isaac_smoke.py                # default GPU (L4)
  uv run modal run modal_apps/isaac_smoke.py --gpu L40S --num-envs 4096
"""

import modal

ISAACSIM = "5.1.0"
ISAACLAB = "2.3.2.post1"

image = (
  modal.Image.from_registry("nvidia/cuda:12.8.1-runtime-ubuntu22.04", add_python="3.11")
  .apt_install(
    # X/GL libs Kit loads even when headless, plus the Vulkan loader.
    "libglu1-mesa", "libgl1", "libegl1", "libxrender1", "libxt6", "libsm6",
    "libice6", "libxrandr2", "libxi6", "libxinerama1", "libxcursor1", "libvulkan1",
    "libgomp1",  # OpenMP runtime; Isaac's USD libraries fail to load without it
  )
  .pip_install(
    "torch==2.7.0", "torchvision==0.22.0",
    index_url="https://download.pytorch.org/whl/cu128",
  )
  .pip_install(
    f"isaaclab[isaacsim,all]=={ISAACLAB}",
    f"isaacsim[all,extscache]=={ISAACSIM}",
    extra_index_url="https://pypi.nvidia.com",
  )
  .env({
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "ACCEPT_EULA": "Y",
    "PRIVACY_CONSENT": "Y",
    "NVIDIA_DRIVER_CAPABILITIES": "all",
  })
)

app = modal.App("isaac-smoke", image=image)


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
