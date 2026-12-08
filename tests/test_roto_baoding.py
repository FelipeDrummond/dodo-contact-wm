"""CPU tests for the RoTO Shadow Baoding representation, reward and termination."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from dodo_contact_wm.supermimic.models import Dynamics

N_ENVS, N_ACT = 4096, 20


# --- Test-only reference: line-by-line port of RoTO @ 0fa344e ------------------------
# roto/tasks/baoding/baoding.py: BaodingTaskCfg (134-149), _init_baoding_state goals (313-330),
# _compute_intermediate_values (373-384), _get_rewards (386-410), _get_dones (415-418),
# _reset_target_pose (436-446), update_goal_pos (448-459), distance_reward / compute_rewards
# (522-537). Isaac-only lines (logging, marker visualisation) dropped; no torch.jit.


def roto_cfg():
  cfg = SimpleNamespace()
  cfg.ball_diameter_inches = 1.5
  cfg.ball_radius_m = (cfg.ball_diameter_inches / 2) * 2.54 / 100
  cfg.ball_diameter_m = cfg.ball_radius_m * 2
  cfg.target_offset = cfg.ball_diameter_m / 1.73205080757 + 0.001
  cfg.ball_dist_terminate = 0.15
  cfg.success_tolerance = 0.01
  cfg.palm_target_x = -0.03
  cfg.palm_target_y = -0.38
  cfg.palm_target_z = 0.46
  cfg.diagonal_target_x = cfg.palm_target_x + cfg.target_offset
  cfg.diagonal_target_y = cfg.palm_target_y + cfg.target_offset
  cfg.diagonal_target_z = cfg.palm_target_z + cfg.target_offset
  return cfg


def distance_reward(object_ee_distance, std: float = 0.1):
  r_reach = 1 - torch.tanh(object_ee_distance / std)
  return r_reach


def compute_rewards(goal_reached, ball_1_goal_dist, ball_2_goal_dist):
  dense_dist_reward = (distance_reward(ball_1_goal_dist) + distance_reward(ball_2_goal_dist)) * 0.1
  reach_goal_reward = torch.where(goal_reached == 1, 10, 0).float()
  total_reward = reach_goal_reward + dense_dist_reward
  return total_reward, reach_goal_reward


class RotoBaodingRef:
  def __init__(self, num_envs, ball_goal_idx, reset_goal_1_buf, reset_goal_2_buf):
    self.cfg, self.num_envs, self.device = roto_cfg(), num_envs, "cpu"
    self.reset_goal_1_buf = reset_goal_1_buf.clone()
    self.reset_goal_2_buf = reset_goal_2_buf.clone()
    self.num_rotations = torch.zeros((self.num_envs,), dtype=torch.int, device=self.device)
    target_1 = torch.tensor(
      (self.cfg.palm_target_x, self.cfg.palm_target_y, self.cfg.palm_target_z),
      dtype=torch.float, device=self.device,
    )
    target_2 = torch.tensor(
      (self.cfg.diagonal_target_x, self.cfg.diagonal_target_y, self.cfg.diagonal_target_z),
      dtype=torch.float, device=self.device,
    )
    self.goal_pos1 = target_1.repeat(self.num_envs, 1)
    self.goal_pos2 = target_2.repeat(self.num_envs, 1)
    self.ball_goal_idx = ball_goal_idx.clone()
    self.update_goal_pos()

  def _compute_intermediate_values(self, ball_1_pos, ball_2_pos):
    self.ball_1_pos = ball_1_pos  # = root_pos_w - env_origins
    self.ball_2_pos = ball_2_pos
    self.balls_center_vector = self.ball_1_pos - self.ball_2_pos
    self.ball_1_goal_dist3 = self.ball_1_pos - self.ball_1_goal_pos
    self.ball_2_goal_dist3 = self.ball_2_pos - self.ball_2_goal_pos
    self.ball_1_goal_dist = torch.norm(self.ball_1_goal_dist3, dim=1)
    self.ball_2_goal_dist = torch.norm(self.ball_2_goal_dist3, dim=1)
    self.ball_dist = torch.norm(self.balls_center_vector, dim=1)

  def _get_rewards(self):
    self.reset_goal_1_buf[self.ball_1_goal_dist <= self.cfg.success_tolerance] = True
    self.reset_goal_2_buf[self.ball_2_goal_dist <= self.cfg.success_tolerance] = True
    goal_reached = (self.reset_goal_1_buf & self.reset_goal_2_buf).float()
    goal_reached_ids = goal_reached.nonzero(as_tuple=False).squeeze(-1)
    total_reward, reach_goal_reward = compute_rewards(
      goal_reached, self.ball_1_goal_dist, self.ball_2_goal_dist,
    )
    if len(goal_reached_ids) > 0:
      self._reset_target_pose(goal_reached_ids)
    return total_reward

  def _get_dones_termination(self):
    out_of_reach = self.ball_dist >= self.cfg.ball_dist_terminate
    ball_1_fall = self.ball_1_pos[:, 2] < 0.3
    ball_2_fall = self.ball_2_pos[:, 2] < 0.3
    termination = out_of_reach | ball_1_fall | ball_2_fall
    return termination

  def _reset_target_pose(self, reached_goal_ids):
    self.ball_goal_idx[reached_goal_ids] = ~self.ball_goal_idx[reached_goal_ids]
    self.update_goal_pos()
    self.num_rotations[reached_goal_ids] += 1
    self.reset_goal_1_buf[reached_goal_ids] = 0
    self.reset_goal_2_buf[reached_goal_ids] = 0

  def update_goal_pos(self):
    self.ball_1_goal_pos = torch.where(self.ball_goal_idx.unsqueeze(-1), self.goal_pos2, self.goal_pos1)
    self.ball_2_goal_pos = torch.where(self.ball_goal_idx.unsqueeze(-1), self.goal_pos1, self.goal_pos2)


# --- Random plausible states ---------------------------------------------------------


def random_case(seed: int = 0, n: int = N_ENVS, num_joints: int = B.SHADOW_NUM_JOINTS):
  """Reference env + matching full state; balls 0-3 cm from their goals (~1/3 within tol)."""
  g = torch.Generator().manual_seed(seed)
  idx = torch.rand(n, generator=g) < 0.5
  l1, l2 = torch.rand(n, generator=g) < 0.3, torch.rand(n, generator=g) < 0.3
  ref = RotoBaodingRef(n, idx, l1, l2)

  def near(goal):
    u = torch.randn(n, 3, generator=g)
    u = u / u.norm(dim=-1, keepdim=True)
    return goal + 0.03 * torch.rand(n, 1, generator=g) * u

  b1, b2 = near(ref.ball_1_goal_pos), near(ref.ball_2_goal_pos)
  rest = torch.randn(n, B.JOINT_OFFSET - 14 + 2 * num_joints, generator=g)
  state = torch.cat(
    [ref.ball_1_goal_pos, ref.ball_2_goal_pos, l1.float()[:, None], l2.float()[:, None], b1, b2, rest], -1
  )
  return ref, state


def test_constants_match_roto_cfg():
  cfg = roto_cfg()
  assert B.GOAL_POS_1 == (cfg.palm_target_x, cfg.palm_target_y, cfg.palm_target_z)
  assert B.GOAL_POS_2 == (cfg.diagonal_target_x, cfg.diagonal_target_y, cfg.diagonal_target_z)
  assert B.BALL_RADIUS_M == cfg.ball_radius_m


def test_reward_exact_matches_roto():
  ref, state = random_case()
  ref._compute_intermediate_values(state[:, B.BALL_1_POS], state[:, B.BALL_2_POS])
  r_ref = ref._get_rewards()
  r = B.baoding_reward(state, goal_bonus="exact")
  assert r.shape == (N_ENVS,)
  n_bonus = (r_ref > 5).sum().item()
  assert 0.05 * N_ENVS < n_bonus < 0.95 * N_ENVS, "test states should mix reached / not reached"
  torch.testing.assert_close(r, r_ref, atol=1e-5, rtol=0)

  # Goal rule: goals swapped and latches cleared exactly as RoTO's _reset_target_pose.
  aux = B.goal_update(state)
  torch.testing.assert_close(aux[:, B.GOAL_1], ref.ball_1_goal_pos, atol=0, rtol=0)
  torch.testing.assert_close(aux[:, B.GOAL_2], ref.ball_2_goal_pos, atol=0, rtol=0)
  assert torch.equal(aux[:, B.LATCH_1] > 0.5, ref.reset_goal_1_buf)
  assert torch.equal(aux[:, B.LATCH_2] > 0.5, ref.reset_goal_2_buf)


def test_reward_smooth_converges_to_exact():
  _, state = random_case(seed=1)
  exact = B.baoding_reward(state, goal_bonus="exact")
  d1 = (state[:, B.BALL_1_POS] - state[:, B.GOAL_1]).norm(dim=-1)
  d2 = (state[:, B.BALL_2_POS] - state[:, B.GOAL_2]).norm(dim=-1)
  margin = torch.minimum((d1 - B.SUCCESS_TOLERANCE).abs(), (d2 - B.SUCCESS_TOLERANCE).abs())
  taus = (1e-3, 1e-4, 1e-5, 1e-6)
  errs = [(B.baoding_reward(state, goal_bonus="smooth", tau=t) - exact).abs() for t in taus]
  mean_errs = [e.mean().item() for e in errs]
  far = margin > 20 * taus[-1]  # away from the step's edge
  print(f"smooth vs exact, tau {taus}: mean |dr| {mean_errs}; "
        f"max |dr| at tau {taus[-1]} with margin > 20 tau: {errs[-1][far].max().item():.1e}")
  assert all(a > b for a, b in zip(mean_errs, mean_errs[1:]))
  assert mean_errs[-1] < 0.01 * mean_errs[0] and errs[-1][far].max() < 1e-5


def test_smooth_bonus_has_gradient_near_goal():
  _, state = random_case(seed=2, n=64)
  state[:, B.LATCH_1], state[:, B.LATCH_2] = 0.0, 1.0
  # Ball 1 just outside its success radius, in a random direction.
  u = torch.randn(64, 3)
  u = u / u.norm(dim=-1, keepdim=True)
  state[:, B.BALL_1_POS] = state[:, B.GOAL_1] + (B.SUCCESS_TOLERANCE + 5e-4) * u

  def grad_ball_1(fn):
    s = state.clone().requires_grad_(True)
    fn(s).sum().backward()
    return s.grad[:, B.BALL_1_POS]

  g_exact = grad_ball_1(lambda s: B.baoding_reward(s, goal_bonus="exact"))
  g_smooth = grad_ball_1(lambda s: B.baoding_reward(s, goal_bonus="smooth", tau=1e-3))
  # Exact: only the dense term has a gradient (same as the RoTO port under autograd).
  s = state.clone().requires_grad_(True)
  ref = RotoBaodingRef(64, torch.zeros(64, dtype=torch.bool), torch.zeros(64, dtype=torch.bool),
                       torch.ones(64, dtype=torch.bool))
  ref.ball_1_goal_pos, ref.ball_2_goal_pos = state[:, B.GOAL_1], state[:, B.GOAL_2]
  ref._compute_intermediate_values(s[:, B.BALL_1_POS], s[:, B.BALL_2_POS])
  ref._get_rewards().sum().backward()
  torch.testing.assert_close(g_exact, s.grad[:, B.BALL_1_POS])
  # Smooth bonus: extra gradient pointing toward the goal (descending the distance).
  g_bonus = g_smooth - g_exact
  assert (g_bonus.norm(dim=-1) > 1.0).all()
  assert ((g_bonus * u).sum(-1) < 0).all()


def test_term_prob_matches_roto_as_softness_vanishes():
  ref, state = random_case(seed=3)
  # Spread balls so that all three conditions occur.
  g = torch.Generator().manual_seed(3)
  state[:, B.BALL_1_POS] += 0.12 * torch.randn(N_ENVS, 3, generator=g)
  ref._compute_intermediate_values(state[:, B.BALL_1_POS], state[:, B.BALL_2_POS])
  term = ref._get_dones_termination()
  assert 0.05 * N_ENVS < term.sum() < 0.95 * N_ENVS
  p = B.baoding_term_prob(state, softness=1e-7)
  assert torch.equal(p > 0.5, term)
  assert (B.baoding_term_prob(state, softness=0.01) - term.float()).abs().mean() < 0.2


def test_representation_round_trip_and_dims():
  rep = B.BaodingRepresentation()
  _, state = random_case(seed=4, n=32)
  assert rep.full_state_dim == state.shape[-1] == 26 + 2 * 24
  r, a = rep.represent(state), rep.extract_aux_state(state)
  assert r.shape == (32, rep.rep_state_dim) and a.shape == (32, B.AUX_DIM)
  assert torch.equal(torch.cat([a, r], -1), state)
  blocks = rep.loss_blocks(r, a)
  assert set(blocks) == set(rep.nominal_errors)
  assert sum(b.shape[-1] for b in blocks.values()) == rep.rep_state_dim

  # Balls far from goals, no latches: aux is untouched by the goal rule.
  state[:, B.BALL_POS] += 1.0
  state[:, B.LATCH_1] = state[:, B.LATCH_2] = 0.0
  r, a = rep.represent(state), rep.extract_aux_state(state)
  zero = torch.zeros(32, rep.prediction_dim)
  next_a, next_r = rep.apply_prediction(a, r, zero, rep.dt)
  assert torch.equal(next_a, a)
  # Zero prediction: velocities kept, positions advance by v dt.
  before, after = rep.loss_blocks(r, a), rep.loss_blocks(next_r, next_a)
  for k in ("joint_vel", "ball_lin_vel", "ball_ang_vel"):
    assert torch.equal(after[k], before[k]), k
  torch.testing.assert_close(after["ball_pos"], before["ball_pos"] + rep.dt * before["ball_lin_vel"])
  torch.testing.assert_close(after["joint_pos"], before["joint_pos"] + rep.dt * before["joint_vel"])
  # At rest, a zero prediction leaves the state unchanged.
  state[:, B.BALL_LIN_VEL] = state[:, B.BALL_ANG_VEL] = 0.0
  state[:, B.JOINT_OFFSET + 24:] = 0.0
  r = rep.represent(state)
  assert torch.equal(rep.apply_prediction(a, r, zero, rep.dt)[1], r)


def test_apply_prediction_switches_goals():
  rep = B.BaodingRepresentation()
  _, state = random_case(seed=5, n=8)
  state[:, B.BALL_LIN_VEL] = state[:, B.BALL_ANG_VEL] = 0.0
  state[:, B.BALL_1_POS] = state[:, B.GOAL_1]
  state[:, B.BALL_2_POS] = state[:, B.GOAL_2]
  next_a, _ = rep.apply_prediction(rep.extract_aux_state(state), rep.represent(state),
                                   torch.zeros(8, rep.prediction_dim), rep.dt)
  assert torch.equal(next_a[:, B.GOAL_1], state[:, B.GOAL_2])
  assert torch.equal(next_a[:, B.GOAL_2], state[:, B.GOAL_1])
  assert (next_a[:, [B.LATCH_1, B.LATCH_2]] == 0).all()


def make_learner(action_key: str = "action"):
  rep = B.BaodingRepresentation()
  dyn = Dynamics(rep, N_ACT, sim_ctx_dim=1, action_scale=torch.ones(N_ACT),
                 action_offset=torch.zeros(N_ACT), hidden_dims=(64, 64))
  cfg = WorldModelLearnerCfg(lr=1e-3, num_batches=2, batch_size=32, horizon=4, action_key=action_key)
  return rep, WorldModelLearner(dyn, rep, cfg)


def random_windows(rep, batch: int, horizon: int, action_key: str):
  _, state = random_case(seed=6, n=batch * horizon)
  return TensorDict({
    "state": state.reshape(batch, horizon, -1),
    action_key: torch.rand(batch, horizon, N_ACT) * 2 - 1,
    "sim_ctx": torch.zeros(batch, horizon, 1),
  }, batch_size=[batch, horizon])


def test_wm_learner_step_runs():
  torch.manual_seed(0)
  rep, learner = make_learner()
  data = [random_windows(rep, 32, 4, "action") for _ in range(2)]
  learner.update_normalization(data[0]["state"], data[0]["action"])
  stats = learner.update(data)
  assert set(stats) == {"Loss/state", *(f"Loss/{k}" for k in rep.nominal_errors)}
  assert all(torch.isfinite(v) for v in stats.values())


def test_action_key_flag():
  torch.manual_seed(0)
  rep, learner = make_learner("intended_action")
  data = [random_windows(rep, 32, 4, "intended_action") for _ in range(2)]
  learner.update_normalization(data[0]["state"], data[0]["intended_action"])
  stats = learner.update(data)  # no "action" key in the data: must read "intended_action"
  assert torch.isfinite(stats["Loss/state"])
  _, default = make_learner()
  with pytest.raises(KeyError):
    default.update(data)
