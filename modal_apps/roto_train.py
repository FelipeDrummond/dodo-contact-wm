"""P0.3b (LAT-36): full RoTO PPO training run on Modal, detached.

Runs scripts/roto_train_bench.py (RoTO's train.py with a working step cap, wandb off and a
clean exit; see its docstring). Logs, TensorBoard files and checkpoints go to the Modal
volume "roto-data" under /runs/<run_name>/, committed every 10 minutes, so the run
survives a disconnected client and partial results are readable while it runs.

Published recipe (from the roto2_icra_results logs): about 8k training envs, 200M steps.

  uv run modal run --detach modal_apps/roto_train.py --run-name baoding_s0 --seed 0
  uv run modal volume ls roto-data /runs/baoding_s0
"""

import time
from pathlib import Path

import modal

from dodo_contact_wm.modal_images import roto_image

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = "/opt/roto/scripts"

app = modal.App("roto-train")
image = roto_image.add_local_file(REPO / "scripts/roto_train_bench.py", f"{SCRIPTS}/roto_train_bench.py")
volume = modal.Volume.from_name("roto-data")


@app.function(image=image, gpu="L4", timeout=6 * 3600, volumes={"/data": volume})
def train(run_name: str, seed: int, num_envs: int, max_steps_m: float) -> dict:
  import os
  import subprocess

  out = Path("/data/runs") / run_name
  assert not out.exists(), f"{out} exists; pick a new run name"
  (out / "logs").mkdir(parents=True)
  # RoTO writes TensorBoard files and checkpoints to <cwd>/logs/...
  os.symlink(out / "logs", f"{SCRIPTS}/logs")
  cmd = ["python", "roto_train_bench.py", "--task", "Baoding", "--robot", "shadow",
         "--agent_cfg", "rl_only_pt", "--num_envs", str(num_envs), "--seed", str(seed),
         "--max_steps_M", str(max_steps_m), "--headless"]
  (out / "cmd.txt").write_text(" ".join(cmd) + "\n")
  t0 = time.time()
  with open(out / "train.log", "w") as log:
    proc = subprocess.Popen(cmd, cwd=SCRIPTS, stdout=log, stderr=subprocess.STDOUT,
                            env={**os.environ, "WANDB_MODE": "disabled"})
    last_commit = t0
    while proc.poll() is None:
      time.sleep(30)
      if time.time() - last_commit > 600:
        volume.commit()
        last_commit = time.time()
  res = {"returncode": proc.returncode, "wall_s": time.time() - t0}
  (out / "done.txt").write_text(f"{res}\n")
  volume.commit()
  return res


@app.local_entrypoint()
def main(run_name: str, seed: int = 0, num_envs: int = 8192, max_steps_m: float = 200.0):
  call = train.spawn(run_name, seed, num_envs, max_steps_m)
  print(f"spawned {run_name}: function call {call.object_id}")
