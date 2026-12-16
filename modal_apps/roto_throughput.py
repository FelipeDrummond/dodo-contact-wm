"""P0.3c (LAT-36): can we use an L4 better? CPU request and several runs per GPU.

Runs ``n_procs`` copies of scripts/roto_train_bench.py (different seeds, separate log
dirs) on one GPU at the same time, with ``cpu`` cores requested, and samples GPU memory
and utilisation every 5 s. TensorBoard files come back to outputs/p0_3c/<tag>/ for
computing steady-state steps/s per process.

  uv run modal run modal_apps/roto_throughput.py --n-procs 1 --cpu 8 --tag 1proc_cpu8
  uv run modal run modal_apps/roto_throughput.py --n-procs 2 --cpu 8 --tag 2proc_cpu8
"""

import json
import time
from pathlib import Path

import modal

from dodo_contact_wm.modal_images import roto_image

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = "/opt/roto/scripts"

app = modal.App("roto-throughput")
image = roto_image.add_local_file(REPO / "scripts/roto_train_bench.py", f"{SCRIPTS}/roto_train_bench.py")


@app.function(image=image, gpu="L4", cpu=8, timeout=1800)
def run(n_procs: int, num_envs: int, max_steps_m: float) -> dict:
  import os
  import subprocess

  procs = []
  for k in range(n_procs):
    cwd = Path(f"/tmp/run{k}")  # RoTO logs to <cwd>/logs
    cwd.mkdir()
    cmd = ["python", f"{SCRIPTS}/roto_train_bench.py", "--task", "Baoding", "--robot", "shadow",
           "--agent_cfg", "rl_only_pt", "--num_envs", str(num_envs), "--seed", str(k),
           "--max_steps_M", str(max_steps_m), "--headless"]
    env = {**os.environ, "WANDB_MODE": "disabled", "PYTHONPATH": SCRIPTS}
    log = open(cwd / "train.log", "w")
    procs.append(subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, env=env))
  t0, samples = time.time(), []
  while any(p.poll() is None for p in procs):
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    mem, util = (int(x) for x in q.strip().split(","))
    samples.append((round(time.time() - t0, 1), mem, util, os.getloadavg()[0]))
    time.sleep(5)
  events = {str(p.relative_to("/tmp")): p.read_bytes() for p in Path("/tmp").glob("run*/logs/**/events.out.tfevents.*")}
  logs = {f"run{k}": Path(f"/tmp/run{k}/train.log").read_text(errors="replace").splitlines()[-5:] for k in range(n_procs)}
  return {"returncodes": [p.returncode for p in procs], "wall_s": time.time() - t0,
          "samples": samples, "events": events, "log_tails": logs}


@app.local_entrypoint()
def main(tag: str, n_procs: int = 1, cpu: float = 8.0, num_envs: int = 8192, max_steps_m: float = 15.0):
  res = run.with_options(cpu=cpu).remote(n_procs, num_envs, max_steps_m)
  out = REPO / "outputs/p0_3c" / tag
  for rel, data in res.pop("events").items():
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    (out / rel).write_bytes(data)
  out.mkdir(parents=True, exist_ok=True)
  (out / "result.json").write_text(json.dumps({**res, "n_procs": n_procs, "cpu": cpu, "num_envs": num_envs}, indent=1))
  print(tag, "returncodes", res["returncodes"], "wall_s", round(res["wall_s"]))
