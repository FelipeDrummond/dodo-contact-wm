"""P1.4 (LAT-50): train and score Baoding world models on Modal, one L4 per (variant, seed).

Results go to outputs/p1_4/<tag>/, results and model weights to roto-data:/p1_4/<tag>/.

  uv run modal run modal_apps/p1_4_world_model.py --tag smoke --updates 50 --seeds 1 --variants executed
  uv run modal run modal_apps/p1_4_world_model.py --tag v1
  uv run modal run modal_apps/p1_4_world_model.py --tag windows --variants executed --windows 8,17,33
"""

from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
app = modal.App("p1-4-world-model")
image = (
  modal.Image.debian_slim(python_version="3.12")
  .pip_install("torch==2.15.0", "tensordict==0.15.6", "rsl-rl-lib==5.4.2")
  .add_local_python_source("dodo_contact_wm")
  .add_local_file(REPO / "scripts/p1_4_world_model.py", "/root/p1_4_run.py")
)
volume = modal.Volume.from_name("roto-data")


@app.function(image=image, gpu="L4", memory=16384, timeout=3 * 3600, volumes={"/data": volume})
def train(tag: str, variant: str, seed: int, updates: int, window: int) -> tuple[str, str]:
  import subprocess

  name = f"{variant}_w{window}_s{seed}"
  out = Path(f"/data/p1_4/{tag}/{name}")
  subprocess.run(["python", "/root/p1_4_run.py", "--data", "/data/datasets/baoding_v1", "--variant", variant,
                  "--seed", str(seed), "--updates", str(updates), "--window", str(window), "--out", str(out)], check=True)
  volume.commit()
  return name, (out / "result.json").read_text()


@app.local_entrypoint()
def main(tag: str, updates: int = 3000, seeds: int = 3, variants: str = "executed,intended,no_trial37",
         windows: str = "8"):
  outdir = REPO / "outputs/p1_4" / tag
  outdir.mkdir(parents=True, exist_ok=True)
  jobs = [(tag, v, s, updates, int(w)) for v in variants.split(",") for w in windows.split(",") for s in range(seeds)]
  for name, result in train.starmap(jobs):
    (outdir / f"{name}.json").write_text(result)
    print("done", name)
