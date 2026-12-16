"""LAT-48: record Shadow Baoding transitions on Modal into the volume "roto-data", /datasets/<tag>/.

  uv run modal run modal_apps/roto_record.py --tag smoke --num-envs 16 --steps 100
  uv run modal run modal_apps/roto_record.py --tag baoding_v1
  uv run modal run modal_apps/roto_record.py --tag baoding_swaptouch_v1 --swap-touch
"""

import json
from pathlib import Path

import modal

from dodo_contact_wm.modal_images import roto_image

REPO = Path(__file__).resolve().parents[1]
POLICIES = {  # name -> checkpoint glob on the volume
  "blind": "ckpt/shadow_baoding_blind.pt",
  "trial37": "ckpt/shadow_baoding_blind_trial37.pt",
  "failed_s0": "runs/baoding_rl_only_pt_8k_s0/logs/baoding/rl_only_pt/*/checkpoints/best_agent.pt",
}

app = modal.App("roto-record")
image = roto_image.add_local_file(REPO / "scripts/roto_record.py", "/opt/roto/scripts/roto_record.py")
volume = modal.Volume.from_name("roto-data")


@app.function(image=image, gpu="L4", memory=8192, timeout=3600, volumes={"/data": volume})
def record(tag: str, name: str, num_envs: int, steps: int, swap_touch: bool) -> dict:
  import subprocess

  (ckpt,) = Path("/data").glob(POLICIES[name])
  out = Path(f"/data/datasets/{tag}/{name}.pt")
  assert not out.exists(), f"{out} exists; pick a new tag"
  out.parent.mkdir(parents=True, exist_ok=True)
  cmd = ["python", "roto_record.py", "--task", "Baoding", "--robot", "shadow", "--agent_cfg", "rl_only_pt",
         "--checkpoint", str(ckpt), "--headless", "--num_envs", str(num_envs), "--steps", str(steps), "--out", str(out)]
  cmd += ["--swap_touch"] if swap_touch else []
  proc = subprocess.run(cmd, cwd="/opt/roto/scripts", capture_output=True, text=True)
  checks = Path(f"{out}.checks.json")
  if proc.returncode != 0 or not checks.exists():
    return {"name": name, "error": proc.returncode, "log_tail": (proc.stdout + proc.stderr)[-6000:]}
  volume.commit()
  return {"name": name, "bytes": out.stat().st_size, **json.loads(checks.read_text())}


@app.local_entrypoint()
def main(tag: str, num_envs: int = 512, steps: int = 1200, swap_touch: bool = False):
  outdir = REPO / "outputs/p0_7" / tag
  outdir.mkdir(parents=True, exist_ok=True)
  results = list(record.starmap([(tag, name, num_envs, steps, swap_touch) for name in POLICIES]))
  for res in results:
    (outdir / f"{res['name']}.json").write_text(json.dumps(res, indent=1))
    print(res["log_tail"] if "error" in res else json.dumps(res, indent=1))
  assert not any("error" in r for r in results), "a recording failed, see above"
