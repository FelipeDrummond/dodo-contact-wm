"""P0.2 (LAT-35): evaluate published RoTO checkpoints on a Modal GPU.

Checkpoints come from elle-miller/roto_paper_results, uploaded once to the Modal volume
"roto-data" under /ckpt (paths as in that repo):

  uv run modal volume create roto-data
  uv run modal volume put roto-data <roto_paper_results>/roto2_icra_results/checkpoints /ckpt
  uv run modal run modal_apps/roto_eval.py
"""

import json
from pathlib import Path

import modal

from dodo_contact_wm.modal_images import roto_image

REPO = Path(__file__).resolve().parents[1]
CKPTS = {  # checkpoint name in the volume's /ckpt -> (task, robot, agent_cfg)
  "shadow_baoding_blind": ("Baoding", "shadow", "rl_only_pt"),
  "shadow_baoding_blind_trial37": ("Baoding", "shadow", "rl_only_pt"),
}

app = modal.App("roto-eval")
image = roto_image.add_local_file(REPO / "scripts/roto_eval.py", "/opt/roto/scripts/roto_eval.py")
volume = modal.Volume.from_name("roto-data")


@app.function(image=image, gpu="L4", timeout=3600, volumes={"/data": volume})
def evaluate(name: str, num_envs: int, episodes: int) -> dict:
  import subprocess

  task, robot, agent_cfg = CKPTS[name]
  out = f"/tmp/{name}.json"
  cmd = ["python", "roto_eval.py", "--task", task, "--robot", robot, "--agent_cfg", agent_cfg,
         "--checkpoint", f"/data/ckpt/{name}.pt", "--headless", "--num_envs", str(num_envs),
         "--episodes", str(episodes), "--out", out]
  proc = subprocess.run(cmd, cwd="/opt/roto/scripts", capture_output=True, text=True)
  tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-60:])
  if proc.returncode != 0 or not Path(out).exists():
    return {"name": name, "error": f"exit {proc.returncode}", "log_tail": tail}
  return {"name": name, **json.loads(Path(out).read_text()), "log_tail": tail}


@app.local_entrypoint()
def main(num_envs: int = 512, episodes: int = 3, gpu: str = "L4"):
  fn = evaluate.with_options(gpu=gpu)
  outdir = REPO / "outputs/p0_2"
  outdir.mkdir(parents=True, exist_ok=True)
  for name in CKPTS:
    res = fn.remote(name, num_envs, episodes)
    (outdir / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(name, json.dumps({k: v for k, v in res.items() if k != "log_tail"}, indent=1))
    if "error" in res:
      print(res["log_tail"])
