"""P0.3a (LAT-36): RoTO PPO training throughput on Shadow Hand Baoding, 4096 envs.

A short run of RoTO's rl_only_pt config (scripts/roto_train_bench.py), capped by a step
budget and a wall-clock limit. Returns the log tail, startup markers, peak GPU memory
(nvidia-smi, polled every 5 s) and the TensorBoard event files, written locally to
outputs/p0_3a/<gpu>/.

  uv run modal run modal_apps/roto_train_bench.py --gpu L4 --max-steps-m 20
"""

import json
import time
from pathlib import Path

import modal

from dodo_contact_wm.modal_images import roto_image

REPO = Path(__file__).resolve().parents[1]

app = modal.App("roto-train-bench")
image = roto_image.add_local_file(
  REPO / "scripts/roto_train_bench.py", "/opt/roto/scripts/roto_train_bench.py"
)


@app.function(image=image, gpu="L4", timeout=1200)
def bench(num_envs: int, max_steps_m: float, wall_limit_s: int) -> dict:
  import os
  import subprocess

  workdir = "/opt/roto/scripts"  # RoTO logs to cwd/logs/...
  cmd = ["python", "roto_train_bench.py", "--task", "Baoding", "--robot", "shadow",
         "--agent_cfg", "rl_only_pt", "--num_envs", str(num_envs), "--seed", "0",
         "--max_steps_M", str(max_steps_m), "--headless"]
  env = {**os.environ, "WANDB_MODE": "disabled"}
  t0 = time.time()
  with open("/tmp/train.log", "w") as log:
    proc = subprocess.Popen(cmd, cwd=workdir, stdout=log, stderr=subprocess.STDOUT, env=env)
    peak_mib, gpu_name = 0, ""
    while proc.poll() is None and time.time() - t0 < wall_limit_s:
      q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,name", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
      peak_mib = max(peak_mib, int(q.split(",")[0]))
      gpu_name = q.split(",")[1].strip()
      time.sleep(5)
    killed = proc.poll() is None
    if killed:
      proc.terminate()
      proc.wait(30)
  wall = time.time() - t0
  lines = Path("/tmp/train.log").read_text(errors="replace").splitlines()
  events = {str(p.relative_to(workdir)): p.read_bytes() for p in Path(workdir).rglob("events.out.tfevents.*")}
  return {"returncode": proc.returncode, "killed_at_wall_limit": killed, "wall_s": wall,
          "peak_gpu_mem_mib": peak_mib, "gpu_name": gpu_name,
          "bench_markers": [ln for ln in lines if ln.startswith("BENCH ")],
          "eval_lines": [ln for ln in lines if "M steps (update" in ln],
          "log_tail": "\n".join([ln for ln in lines if "it/s" not in ln and "s/it" not in ln][-80:]),
          "tqdm_tail": lines[-3:], "events": events}


@app.local_entrypoint()
def main(gpu: str = "L4", num_envs: int = 4096, max_steps_m: float = 20.0, wall_limit_s: int = 960):
  assert gpu in ("L4", "L40S"), gpu
  res = bench.with_options(gpu=gpu).remote(num_envs, max_steps_m, wall_limit_s)
  outdir = REPO / "outputs/p0_3a" / gpu
  for rel, data in res.pop("events").items():
    (outdir / rel).parent.mkdir(parents=True, exist_ok=True)
    (outdir / rel).write_bytes(data)
  outdir.mkdir(parents=True, exist_ok=True)
  (outdir / "result.json").write_text(json.dumps(res, indent=1))
  print(json.dumps({k: v for k, v in res.items() if k != "log_tail"}, indent=1))
  print(res["log_tail"])
