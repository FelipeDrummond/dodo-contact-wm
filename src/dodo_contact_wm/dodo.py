"""Dodo biped (dodo_daimao) as an mjlab entity.

Model: assets/dodo_assets/mjcf/dodo_daimao.xml (robot only, no actuators).
PD gains, armature and the home pose are copied from assets/dodo_assets/mjcf/scene.xml,
where they were tuned so the PD controller alone holds the robot upright.
"""

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

REPO_ROOT = Path(__file__).resolve().parents[2]
DODO_XML = REPO_ROOT / "assets" / "dodo_assets" / "mjcf" / "dodo_daimao.xml"

# Placeholder from scene.xml (order of a Unitree Go1 hip motor), not from Dodo motor
# datasheets. Without some armature the light feet chatter on contact.
ARMATURE = 0.005

# Physics timestep scene.xml was validated with (implicitfast integrator).
TIMESTEP = 0.002


def get_spec() -> mujoco.MjSpec:
  assert DODO_XML.exists(), f"{DODO_XML} missing; run `git submodule update --init`"
  return mujoco.MjSpec.from_file(str(DODO_XML))


# Effort limits are the URDF values (actuatorfrcrange in the MJCF).
HIP_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
  target_names_expr=("hip_.*", "upper_leg_.*"),
  stiffness=150.0,
  damping=1.5,
  effort_limit=27.0,
  armature=ARMATURE,
)
KNEE_ANKLE_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
  target_names_expr=("lower_leg_.*", "foot_.*"),
  stiffness=50.0,
  damping=0.8,
  effort_limit=9.0,
  armature=ARMATURE,
)

# scene.xml keyframe "home": bent legs, hip pitch + knee + ankle = 0 (feet parallel
# to the body), foot boxes on the floor.
INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.4168),
  joint_pos={
    "hip_.*": 0.0,
    "upper_leg_.*": 0.45,
    "lower_leg_.*": -1.0,
    "foot_.*": 0.55,
  },
  joint_vel={".*": 0.0},
)

DODO_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(HIP_ACTUATOR_CFG, KNEE_ANKLE_ACTUATOR_CFG),
  soft_joint_pos_limit_factor=0.9,
)


def get_dodo_robot_cfg() -> EntityCfg:
  """Fresh Dodo config; a new instance each call so callers can mutate it."""
  return EntityCfg(
    init_state=INIT_STATE,
    spec_fn=get_spec,
    articulation=DODO_ARTICULATION,
    sort_actuators=True,  # ctrl follows URDF joint order: right leg, then left
  )
