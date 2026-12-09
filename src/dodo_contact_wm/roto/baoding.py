"""Shadow-hand Baoding (RoTO) as a SuperMimic state representation, reward and termination.

Source of truth: ``elle-miller/roto`` @ 0fa344e. Line references below are to
``roto/tasks/baoding/baoding.py`` (``baoding.py:N``), ``roto/tasks/roto_env.py``
(``roto_env.py:N``), ``roto/tasks/robots/shadow/shadow.py`` and ``roto/tasks/physics.py``.

Full state (flat, ``FULL_STATE_DIM = 26 + 2 * num_joints``; positions in the env-local
frame, i.e. ``root_pos_w - scene.env_origins`` as RoTO does in ``baoding.py:373``)::

  slice          quantity                                  role
  0:3            ball 1 goal position                      aux (rule)
  3:6            ball 2 goal position                      aux (rule)
  6              reset_goal_1_buf (ball 1 reached, latched) aux (rule)
  7              reset_goal_2_buf                          aux (rule)
  8:11, 11:14    ball 1 / 2 position                       predicted (integrated)
  14:17, 17:20   ball 1 / 2 linear velocity (world axes)   predicted
  20:23, 23:26   ball 1 / 2 angular velocity (world axes)  predicted
  26:26+N        hand joint positions (all N joints)       predicted (integrated)
  26+N:26+2N     hand joint velocities                     predicted

Rep state = ``full[8:]``; aux = ``full[:8]``.

Choices:

* **What the dynamics depend on.** RoTO's action is a joint-position target,
  ``joint_pos_cmd = scale(action, lower, upper)`` (``roto_env.py:221``), held for the
  ``DECIMATION = 4`` physics substeps (``_apply_action``, ``roto_env.py:232``) by implicit
  PD actuators. There is no action smoothing (``act_moving_average``, ``baoding.py:135``,
  is never read) and ``prev_joint_pos_cmd`` is stored but never used. So the next state
  is a function of (joint pos/vel, ball state, action); no previous command is needed.
* **No ball orientation.** The balls are uniform spheres (``SphereCfg``, ``baoding.py:51``)
  with a single diffuse colour: orientation affects neither physics, reward, termination
  nor any observation. Predicting it would only add a loss term, so the full state omits
  it (and there is no quaternion to keep normalised). Angular velocity is kept: it
  matters for rolling contact.
* **Integration (as SuperMimic's ``GenCoordRepresentation``).** The MLP predicts
  velocity deltas ``[d v_ball (6), d w_ball (6), d qdot (N)]``; positions integrate
  semi-implicitly, ``x' = x + (v + c dv) dt`` with ``c = (D + 1) / (2 D)`` for ``D``
  constant-acceleration substeps, so every prediction is kinematically consistent.
* **Goals are aux, updated by RoTO's rule.** Goals change by rule, not physics:
  ``_get_rewards`` latches ``reset_goal_i_buf`` when ball i is within
  ``success_tolerance`` of its goal (``baoding.py:387-388``); when both are latched,
  ``_reset_target_pose`` flips ``ball_goal_idx``, which swaps the two balls' goals
  (``update_goal_pos``, ``baoding.py:448-459``), and clears both latches
  (``baoding.py:445-446``). The latches carry memory across steps (ball 1 may reach its
  goal several steps before ball 2), so they are part of the state. ``goal_update``
  implements this rule and ``apply_prediction`` applies it to the predicted state, so
  imagined aux matches what ``read_full_state`` records after ``env.step``.
* **Reward timing.** RoTO computes the reward from the post-physics ball positions and the
  goals/latches *before* this step's goal update (``baoding.py:377-396``, then the switch
  at ``baoding.py:407``). So ``baoding_reward`` takes ``cat(aux_t, rep_{t+1})``, not the
  post-update next full state.
* **Not in the state:** ``num_rotations`` (a logging counter, ``baoding.py:405``, equal to
  the number of goal switches) and ``episode_length_buf`` (only for the time-out, a
  truncation, ``baoding.py:419``). Both are for the imagined env to count, if needed.
  Note that ``_reset_idx`` (``baoding.py:423-431``) resets neither the goals nor the
  latches, so they carry over across episodes in RoTO.

Actor observations (``rl_only_pt``: ``prop`` + binary ``tactile``, ``obs_stack: 4``):
``prop`` (``roto_env.py:271-279``) is the actuated joints' normalised positions and
velocities, ``joint_pos_cmd - joint_pos`` and the last action, so it is computable from
this state, the last action and the joint limits. ``tactile`` (``roto_env.py:353-361``) is
``||net_forces_w|| > binary_threshold`` (0.01 N) per contact-sensor body
(distal/middle/proximal links, palm, lfmetacarpal; ``shadow.py:72-76``). Contact forces
are not a function of this state, so imagined tactile needs a contact head (out of scope).
"""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn

# roto/tasks/physics.py:10-11
PHYSICS_DT = 1 / 240
DECIMATION = 4
DT = PHYSICS_DT * DECIMATION  # one RL step

# Shadow Baoding constants: BaodingTaskCfg defaults (baoding.py:134-149), used by BaodingCfg.
BALL_RADIUS_M = (1.5 / 2) * 2.54 / 100
TARGET_OFFSET = 2 * BALL_RADIUS_M / 1.73205080757 + 0.001
GOAL_POS_1 = (-0.03, -0.38, 0.46)  # palm_target_{x,y,z}
GOAL_POS_2 = tuple(x + TARGET_OFFSET for x in GOAL_POS_1)  # diagonal_target_{x,y,z}
SUCCESS_TOLERANCE = 0.01
BALL_DIST_TERMINATE = 0.15
BALL_FALL_Z = 0.3  # hard-coded in _get_dones, baoding.py:416-417
GOAL_BONUS = 10.0  # compute_rewards, baoding.py:535
DENSE_SCALE = 0.1  # baoding.py:534
DENSE_STD = 0.1  # distance_reward default, baoding.py:523

SHADOW_NUM_JOINTS = 24  # Isaac Lab Shadow hand USD (20 actuated, shadow.py:63-66)

# Full-state slices (see module docstring).
GOAL_1, GOAL_2 = slice(0, 3), slice(3, 6)
LATCH_1, LATCH_2 = 6, 7
AUX_DIM = 8
BALL_1_POS, BALL_2_POS = slice(8, 11), slice(11, 14)
BALL_POS = slice(8, 14)
BALL_LIN_VEL = slice(14, 20)
BALL_ANG_VEL = slice(20, 26)
JOINT_OFFSET = 26


def _check(state: torch.Tensor) -> None:
  assert state.shape[-1] >= JOINT_OFFSET, f"not a Baoding full state: {tuple(state.shape)}"


def goal_update(state: torch.Tensor, tolerance: float = SUCCESS_TOLERANCE) -> torch.Tensor:
  """RoTO's goal rule: latch, then swap goals and clear latches where both are latched.

  Args:
    state: (..., D) full state with post-physics ball positions and pre-update aux.

  Returns:
    (..., AUX_DIM) the aux state after the step (``baoding.py:387-389, 436-459``).
  """
  _check(state)
  g1, g2 = state[..., GOAL_1], state[..., GOAL_2]
  d1 = torch.linalg.vector_norm(state[..., BALL_1_POS] - g1, dim=-1)
  d2 = torch.linalg.vector_norm(state[..., BALL_2_POS] - g2, dim=-1)
  l1 = (state[..., LATCH_1] > 0.5) | (d1 <= tolerance)
  l2 = (state[..., LATCH_2] > 0.5) | (d2 <= tolerance)
  reached = (l1 & l2).unsqueeze(-1)  # (..., 1)
  # Flipping ball_goal_idx swaps the balls' goals (update_goal_pos, baoding.py:448-459).
  new_g1 = torch.where(reached, g2, g1)
  new_g2 = torch.where(reached, g1, g2)
  latches = torch.stack([l1, l2], dim=-1) & ~reached
  return torch.cat([new_g1, new_g2, latches.to(state.dtype)], dim=-1)


def baoding_reward(
  state: torch.Tensor,
  *,
  goal_bonus: Literal["exact", "smooth"] = "exact",
  tau: float = 1e-3,
) -> torch.Tensor:
  """RoTO Shadow Baoding reward (``_get_rewards`` + ``compute_rewards``, baoding.py:386-396, 522-537).

  ``r = 0.1 * sum_i (1 - tanh(d_i / 0.1)) + 10 * [l_1 or d_1 <= tol] * [l_2 or d_2 <= tol]``
  with ``d_i`` ball i's distance to its goal and ``l_i`` its latch. ``"smooth"`` replaces
  each indicator ``[d_i <= tol]`` by ``sigmoid((tol - d_i) / tau)``; it tends to the exact
  bonus as ``tau -> 0`` (except at ``d_i = tol``, a null set). RoTO's reward has no
  action terms.

  Args:
    state: (..., D) full state: post-physics balls, pre-update aux (see module docstring).

  Returns:
    (...,) reward.
  """
  _check(state)
  d1 = torch.linalg.vector_norm(state[..., BALL_1_POS] - state[..., GOAL_1], dim=-1)
  d2 = torch.linalg.vector_norm(state[..., BALL_2_POS] - state[..., GOAL_2], dim=-1)
  dense = DENSE_SCALE * ((1 - torch.tanh(d1 / DENSE_STD)) + (1 - torch.tanh(d2 / DENSE_STD)))
  l1, l2 = state[..., LATCH_1], state[..., LATCH_2]
  if goal_bonus == "exact":
    reached = ((l1 > 0.5) | (d1 <= SUCCESS_TOLERANCE)) & ((l2 > 0.5) | (d2 <= SUCCESS_TOLERANCE))
    bonus = GOAL_BONUS * reached.to(state.dtype)
  elif goal_bonus == "smooth":
    assert tau > 0
    s1 = l1 + (1 - l1) * torch.sigmoid((SUCCESS_TOLERANCE - d1) / tau)
    s2 = l2 + (1 - l2) * torch.sigmoid((SUCCESS_TOLERANCE - d2) / tau)
    bonus = GOAL_BONUS * s1 * s2
  else:
    raise ValueError(f"goal_bonus must be 'exact' or 'smooth', got {goal_bonus!r}")
  return dense + bonus


def baoding_term_prob(state: torch.Tensor, softness: float) -> torch.Tensor:
  """Soft version of RoTO's termination (``_get_dones``, baoding.py:415-418).

  Terminates if the balls are ``>= 0.15`` m apart or either ball's z is ``< 0.3`` m. Each
  condition becomes ``sigmoid(margin / softness)`` (softness in metres); they combine as
  independent events, ``1 - prod(1 - p)``. The time-out is a truncation and not included.

  Returns:
    (...,) termination probability.
  """
  _check(state)
  assert softness > 0
  ball_dist = torch.linalg.vector_norm(state[..., BALL_1_POS] - state[..., BALL_2_POS], dim=-1)
  p = torch.stack(
    [
      torch.sigmoid((ball_dist - BALL_DIST_TERMINATE) / softness),
      torch.sigmoid((BALL_FALL_Z - state[..., BALL_1_POS.start + 2]) / softness),
      torch.sigmoid((BALL_FALL_Z - state[..., BALL_2_POS.start + 2]) / softness),
    ],
    dim=-1,
  )
  return 1 - (1 - p).prod(dim=-1)


class BaodingRepresentation(nn.Module):
  """``StateRepresentation`` for Shadow Baoding (layout in the module docstring).

  Nominal errors (Bryson weights, per RL step) are first guesses, to be replaced by the
  residual scale of a trained model: SuperMimic's humanoid joint values scaled down for a
  hand; ball position at half the 1 cm success tolerance; ball angular velocity = linear
  velocity / ball radius, so a rolling-consistent error weighs the same in both groups.
  """

  nominal_errors = {
    "joint_pos": 0.05,  # rad
    "joint_vel": 1.0,  # rad/s
    "ball_pos": 0.005,  # m
    "ball_lin_vel": 0.1,  # m/s
    "ball_ang_vel": 0.1 / BALL_RADIUS_M,  # rad/s
  }

  def __init__(self, num_joints: int = SHADOW_NUM_JOINTS, decimation: int = DECIMATION):
    super().__init__()
    self.num_joints = num_joints
    self.dt = DT
    self.substep_coeff = (decimation + 1) / (2 * decimation)
    self.full_state_dim = JOINT_OFFSET + 2 * num_joints
    self.rep_state_dim = self.full_state_dim - AUX_DIM
    self.prediction_dim = 12 + num_joints  # [d lin_vel (6), d ang_vel (6), d joint_vel (N)]

  def _split_rep(self, rep: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(..., rep_state_dim) -> ball_pos (6), lin_vel (6), ang_vel (6), qj (N), vj (N)."""
    assert rep.shape[-1] == self.rep_state_dim, rep.shape
    o, n = AUX_DIM, self.num_joints
    j = JOINT_OFFSET - o
    return (
      rep[..., BALL_POS.start - o : BALL_POS.stop - o],
      rep[..., BALL_LIN_VEL.start - o : BALL_LIN_VEL.stop - o],
      rep[..., BALL_ANG_VEL.start - o : BALL_ANG_VEL.stop - o],
      rep[..., j : j + n],
      rep[..., j + n : j + 2 * n],
    )

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    assert full_state.shape[-1] == self.full_state_dim, full_state.shape
    return full_state[..., AUX_DIM:]

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    assert full_state.shape[-1] == self.full_state_dim, full_state.shape
    return full_state[..., :AUX_DIM]

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Semi-implicit integration of velocity deltas, then RoTO's goal rule on the aux."""
    assert aux_state.shape[-1] == AUX_DIM and prediction.shape[-1] == self.prediction_dim
    pos, lin_vel, ang_vel, qj, vj = self._split_rep(rep_state)
    d_lin, d_ang, d_vj = prediction[..., :6], prediction[..., 6:12], prediction[..., 12:]
    c = self.substep_coeff
    next_rep = torch.cat(
      [
        pos + (lin_vel + c * d_lin) * dt,
        lin_vel + d_lin,
        ang_vel + d_ang,
        qj + (vj + c * d_vj) * dt,
        vj + d_vj,
      ],
      dim=-1,
    )
    next_aux = goal_update(torch.cat([aux_state, next_rep], dim=-1))
    return next_aux, next_rep

  def loss_blocks(self, rep_state: torch.Tensor, aux_state: torch.Tensor) -> dict[str, torch.Tensor]:
    del aux_state  # goals and latches follow by rule from the predicted balls
    pos, lin_vel, ang_vel, qj, vj = self._split_rep(rep_state)
    return {
      "joint_pos": qj,
      "joint_vel": vj,
      "ball_pos": pos,
      "ball_lin_vel": lin_vel,
      "ball_ang_vel": ang_vel,
    }


def read_full_state(env: Any) -> torch.Tensor:
  """Full state of a live RoTO ``BaodingShadowEnv``, shape (num_envs, 26 + 2 * num_joints).

  Needs Isaac Sim; checked against it by scripts/roto_record.py (LAT-48). Call after ``env.step`` (goals switched, done envs reset).
  Attributes: ``ball_{1,2}_goal_pos`` (``baoding.py:449-459``), ``reset_goal_{1,2}_buf``
  (``baoding.py:289-290``), ``ball_{1,2}.data.root_pos_w`` minus ``scene.env_origins``
  (``baoding.py:373-374``), ``ball_{1,2}.data.root_lin_vel_w`` (``baoding.py:361``),
  ``robot.data.joint_pos`` / ``joint_vel`` (``roto_env.py:394-395``). ``root_ang_vel_w`` is
  Isaac Lab's ``RigidObjectData`` API; RoTO itself never reads it.
  """
  b1, b2, origins = env.ball_1.data, env.ball_2.data, env.scene.env_origins
  return torch.cat(
    [
      env.ball_1_goal_pos,
      env.ball_2_goal_pos,
      env.reset_goal_1_buf.float().unsqueeze(-1),
      env.reset_goal_2_buf.float().unsqueeze(-1),
      b1.root_pos_w - origins,
      b2.root_pos_w - origins,
      b1.root_lin_vel_w,
      b2.root_lin_vel_w,
      b1.root_ang_vel_w,
      b2.root_ang_vel_w,
      env.robot.data.joint_pos,
      env.robot.data.joint_vel,
    ],
    dim=-1,
  )
