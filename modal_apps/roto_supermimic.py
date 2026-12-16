"""P1.5 (LAT-51): SuperMimic's full loop on Shadow Baoding, on one Modal L4.

main starts the run and returns: with --detach it then needs nothing from this machine. It writes to
roto-data:/p1_5/<run_name>/ (committed every 5 minutes), with a file "finished" or "failed" at the end. --extra is passed on to scripts/roto_supermimic.py.

  uv run modal run --detach modal_apps/roto_supermimic.py::main --run-name smoke --steps-m 1
  uv run modal run --detach modal_apps/roto_supermimic.py::main --run-name short_s0 --steps-m 20

(With two entrypoints, name one: modal_apps/roto_supermimic.py::main or ::evaluate_runs.)
"""

from pathlib import Path

import modal

from dodo_contact_wm.modal_images import roto_base_image

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = "/opt/roto/scripts"

app = modal.App("roto-supermimic")
# The learners need torch >= 2.9 (Muon) and rsl_rl 5; Isaac Lab 2.3.2 accepts newer versions than its image has.
image = (
  roto_base_image.apt_install("gcc", "libc6-dev")  # triton (torch.compile) builds a small C library
  .pip_install("torch==2.15.0", "torchvision", "tensordict==0.15.6", "rsl-rl-lib==5.4.2", "numpy<2")
  .add_local_python_source("dodo_contact_wm")
  .add_local_file(REPO / "scripts/roto_supermimic.py", f"{SCRIPTS}/roto_supermimic.py")
  .add_local_file(REPO / "scripts/roto_supermimic_eval.py", f"{SCRIPTS}/roto_supermimic_eval.py")
)
volume = modal.Volume.from_name("roto-data")


@app.function(image=image, gpu="L4", memory=16384, timeout=10 * 3600, volumes={"/data": volume})
def train(run_name: str, steps_m: float, seed: int, extra: str) -> None:
  import shlex
  import subprocess
  import time

  out = Path("/data/p1_5") / run_name
  assert not out.exists(), f"{out} exists; pick a new run name"
  out.mkdir(parents=True)
  cmd = ["python", "roto_supermimic.py", "--steps_M", str(steps_m), "--seed", str(seed), "--out", str(out), "--headless",
         *shlex.split(extra)]
  with open(out / "train.log", "w") as log:
    proc = subprocess.Popen(cmd, cwd=SCRIPTS, stdout=log, stderr=subprocess.STDOUT)
    last_commit = time.time()
    while proc.poll() is None:
      time.sleep(5)
      if time.time() - last_commit > 300:
        volume.commit()
        last_commit = time.time()
  if not (out / "finished").exists():
    (out / "failed").touch()
  volume.commit()


@app.local_entrypoint()
def main(run_name: str, steps_m: float, seed: int = 0, extra: str = ""):
  print(run_name, train.spawn(run_name, steps_m, seed, extra).object_id)


@app.function(image=image, gpu="L4", memory=16384, timeout=3600, volumes={"/data": volume})
def evaluate(run_names: list[str], extra: str) -> str:
  import shlex
  import subprocess

  cmd = ["python", "roto_supermimic_eval.py", "--headless", "--out", "/tmp/eval.json",
         "--checkpoints", *[f"/data/p1_5/{r}/checkpoint.pt" for r in run_names], *shlex.split(extra)]
  proc = subprocess.run(cmd, cwd=SCRIPTS, capture_output=True, text=True)
  if not Path("/tmp/eval.json").exists():
    raise RuntimeError((proc.stdout + proc.stderr)[-8000:])
  volume.commit()
  return Path("/tmp/eval.json").read_text()


@app.local_entrypoint()
def evaluate_runs(run_names: str, out: str, extra: str = ""):
  """--run-names a,b,c --out <name>: writes outputs/p1_5/<name>.json."""
  result = evaluate.remote(run_names.split(","), extra)
  (REPO / "outputs/p1_5" / f"{out}.json").write_text(result)
  print(result)
