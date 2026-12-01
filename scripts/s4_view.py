"""Replay the S4 zero-action trajectory (env 0) in the MuJoCo viewer.

macOS needs mjpython for the passive viewer. With a uv-managed Python, mjpython
cannot find libpython, so point it at uv's Python lib dir:
  DYLD_LIBRARY_PATH="$(uv run python -c 'import sys; print(sys.base_prefix)')/lib" \
    uv run mjpython scripts/s4_view.py
"""

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from mjlab.scene import Scene, SceneCfg
from mjlab.terrains import TerrainEntityCfg

from dodo_contact_wm.dodo import get_dodo_robot_cfg


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--traj", type=Path, default=Path("outputs/s4/qpos.npz"))
  p.add_argument("--env", type=int, default=0)
  args = p.parse_args()

  f = np.load(args.traj)
  qpos = f["qpos"][:, args.env]  # (T, nq)
  control_dt = float(f["control_dt"])

  scene = Scene(
    SceneCfg(num_envs=1, terrain=TerrainEntityCfg(terrain_type="plane"),
             entities={"robot": get_dodo_robot_cfg()}),
    device="cpu",
  )
  m = scene.compile()
  assert m.nq == qpos.shape[1], (m.nq, qpos.shape)
  d = mujoco.MjData(m)

  with mujoco.viewer.launch_passive(m, d) as v:
    while v.is_running():
      for q in qpos:
        if not v.is_running():
          break
        d.qpos[:] = q
        d.qpos[:2] -= qpos[0, :2]  # recentre: env 0 may sit off-origin
        mujoco.mj_forward(m, d)
        v.sync()
        time.sleep(control_dt)


if __name__ == "__main__":
  main()
