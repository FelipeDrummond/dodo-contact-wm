"""IC.0b (LAT-49): history vs touch on recorded data, one L4 per (dataset, arch, seed).

  uv run modal run modal_apps/ic0b_history.py --tag smoke --steps 200 --seeds 1
  uv run modal run modal_apps/ic0b_history.py --tag v1
"""

from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
app = modal.App("ic0b-history")
image = (
  modal.Image.debian_slim(python_version="3.12")
  .pip_install("torch==2.15.0", "tensordict==0.15.6", "rsl-rl-lib==5.4.2")
  .add_local_python_source("dodo_contact_wm")
  .add_local_file(REPO / "scripts/ic0b_history.py", "/root/ic0b_run.py")
)
volume = modal.Volume.from_name("roto-data")


@app.function(image=image, gpu="L4", memory=16384, timeout=3 * 3600, volumes={"/data": volume})
def run(dataset: str, arch: str, seed: int, steps: int) -> tuple[str, str]:
  import subprocess

  subprocess.run(["python", "/root/ic0b_run.py", "--data", "/data/datasets", "--dataset", dataset, "--arch", arch,
                  "--seed", str(seed), "--steps", str(steps), "--out", "/tmp/result.json"], check=True)
  return f"{dataset}_{arch}_s{seed}", Path("/tmp/result.json").read_text()


@app.local_entrypoint()
def main(tag: str, steps: int = 10000, seeds: int = 3):
  outdir = REPO / "outputs/ic0b" / tag
  outdir.mkdir(parents=True, exist_ok=True)
  jobs = [(d, a, s, steps) for d, a in (("swap", "mlp"), ("swap", "gru"), ("own", "mlp")) for s in range(seeds)]
  for name, result in run.starmap(jobs):
    (outdir / f"{name}.json").write_text(result)
    print("done", name)
