"""Runs scripts/p1_5_frozen_model.py on one Modal L4 (LAT-51). Needs nothing local once started with --detach.

Reads roto-data:/p1_5/<run>/checkpoint.pt, rollouts_train/<run>.pt and rollouts/<run>.pt (recorded with
modal_apps/roto_supermimic.py::evaluate_runs); writes roto-data:/p1_5/<name>/, with "finished" or "failed" at the end.

  uv run modal run --detach modal_apps/p1_5_frozen_model.py --run real_r64_p1 --name frozen_real_r64_p1
"""

from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
app = modal.App("p1-5-frozen-model")
image = (
  modal.Image.debian_slim(python_version="3.12")
  .pip_install("torch==2.15.0", "tensordict==0.15.6", "rsl-rl-lib==5.4.2")
  .add_local_python_source("dodo_contact_wm")
  .add_local_file(REPO / "scripts/p1_5_frozen_model.py", "/root/run_frozen.py")
)
volume = modal.Volume.from_name("roto-data")


@app.function(image=image, gpu="L4", memory=16384, timeout=2 * 3600, volumes={"/data": volume})
def train(run: str, name: str, minutes: float, eval_every: int) -> None:
  import subprocess

  root, out = Path("/data/p1_5"), Path("/data/p1_5") / name
  assert not out.exists(), f"{out} exists; pick a new name"
  out.mkdir(parents=True)
  with open(out / "train.log", "w") as log:
    code = subprocess.run(["python", "/root/run_frozen.py", "--checkpoint", str(root / run / "checkpoint.pt"),
                           "--train", str(root / "rollouts_train" / f"{run}.pt"), "--test", str(root / "rollouts" / f"{run}.pt"),
                           "--minutes", str(minutes), "--eval_every", str(eval_every), "--out", str(out)],
                          stdout=log, stderr=subprocess.STDOUT).returncode
  (out / ("failed" if code else "finished")).touch()
  volume.commit()


@app.local_entrypoint()
def main(run: str, name: str, minutes: float = 45, eval_every: int = 200):
  print(name, train.spawn(run, name, minutes, eval_every).object_id)
