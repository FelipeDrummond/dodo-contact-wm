"""S4 (LAT-18): load Dodo in mjlab and run zero-action steps.

Zero action = mjlab's joint-position action at 0, i.e. PD targets held at the
default (home) pose. Checks for NaNs and reports base height and uprightness.
Saves the qpos trajectory so `scripts/s4_view.py` can replay it in the viewer.

  uv run python scripts/s4_zero_action.py
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from dodo_contact_wm.dodo import TIMESTEP, get_dodo_robot_cfg

log = logging.getLogger("s4")


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--steps", type=int, default=1000, help="control steps")
  p.add_argument("--decimation", type=int, default=10, help="physics steps per control step")
  p.add_argument("--num-envs", type=int, default=4)
  p.add_argument("--device", default="cpu")
  p.add_argument("--out", type=Path, default=Path("outputs/s4/qpos.npz"))
  args = p.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  torch.manual_seed(0)

  scene = Scene(
    SceneCfg(
      num_envs=args.num_envs,
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": get_dodo_robot_cfg()},
    ),
    device=args.device,
  )
  sim = Simulation(
    num_envs=args.num_envs,
    cfg=SimulationCfg(mujoco=MujocoCfg(timestep=TIMESTEP, integrator="implicitfast")),
    model=scene.compile(),
    device=args.device,
  )
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot = scene["robot"]

  # Start every env in the home pose, at its own origin.
  root = robot.data.default_root_state.clone()  # (N, 13)
  root[:, :3] += scene.env_origins
  robot.write_root_state_to_sim(root)
  q0 = robot.data.default_joint_pos.clone()  # (N, 8)
  robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
  sim.forward()
  log.info("joints %s", robot.joint_names)
  log.info("dt=%.4f s, control at %.0f Hz, %d envs on %s",
           TIMESTEP, 1 / (TIMESTEP * args.decimation), args.num_envs, args.device)

  qpos_traj = np.empty((args.steps + 1, args.num_envs, sim.mj_model.nq), dtype=np.float32)
  qpos_traj[0] = sim.data.qpos.cpu().numpy()
  z0 = robot.data.root_link_pos_w[:, 2].clone()
  z_min = z0.clone()
  t0 = time.perf_counter()
  for k in range(args.steps):
    robot.set_joint_position_target(q0)  # zero action
    for _ in range(args.decimation):
      scene.write_data_to_sim()
      sim.step()
      scene.update(dt=TIMESTEP)
    qpos, qvel = sim.data.qpos, sim.data.qvel
    if not (torch.isfinite(qpos).all() and torch.isfinite(qvel).all()):
      raise RuntimeError(f"non-finite state at control step {k}")
    qpos_traj[k + 1] = qpos.cpu().numpy()
    z_min = torch.minimum(z_min, robot.data.root_link_pos_w[:, 2])
  wall = time.perf_counter() - t0

  z1 = robot.data.root_link_pos_w[:, 2]
  up_z = -robot.data.projected_gravity_b[:, 2]  # 1 = upright
  joint_err = (robot.data.joint_pos - q0).abs().max()
  log.info("%d control steps (%.1f s sim) in %.1f s wall, no NaNs",
           args.steps, args.steps * args.decimation * TIMESTEP, wall)
  log.info("base z start %s", z0.cpu().numpy().round(4))
  log.info("base z end   %s", z1.cpu().numpy().round(4))
  log.info("base z min   %s", z_min.cpu().numpy().round(4))
  log.info("uprightness (1 = upright) %s", up_z.cpu().numpy().round(4))
  log.info("max |joint pos - home| at end: %.4f rad", joint_err.item())

  args.out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(args.out, qpos=qpos_traj,
                      control_dt=TIMESTEP * args.decimation)
  log.info("saved %s, qpos shape %s", args.out, qpos_traj.shape)


if __name__ == "__main__":
  main()
