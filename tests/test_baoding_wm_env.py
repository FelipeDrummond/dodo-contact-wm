"""CPU tests for the imagined Baoding env and one policy update through it."""

import torch
from tensordict import TensorDict

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.roto.baoding_wm_env import BaodingWMEnv, StateMLP, straight_through_reward
from dodo_contact_wm.supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
)
from dodo_contact_wm.supermimic.models import Dynamics

D = B.JOINT_OFFSET + 2 * B.SHADOW_NUM_JOINTS


def states(n: int, offset_m: float) -> torch.Tensor:
  """Balls at rest, each ``offset_m`` above its goal."""
  s = torch.zeros(n, D)
  s[:, B.GOAL_1], s[:, B.GOAL_2] = torch.tensor(B.GOAL_POS_1), torch.tensor(B.GOAL_POS_2)
  s[:, B.BALL_1_POS], s[:, B.BALL_2_POS] = s[:, B.GOAL_1], s[:, B.GOAL_2]
  s[:, [B.BALL_1_POS.start + 2, B.BALL_2_POS.start + 2]] += offset_m
  return s


def make_env() -> BaodingWMEnv:
  rep = B.BaodingRepresentation()
  return BaodingWMEnv(Dynamics(rep, 20, 1, torch.ones(20), torch.zeros(20), (32, 32, 32)), rep)


def start(state: torch.Tensor) -> TensorDict:
  return TensorDict({"state": state, "sim_ctx": torch.zeros(len(state), 1)}, batch_size=[len(state)])


def test_straight_through_reward_is_exact_and_pulls_balls_to_goals():
  s = states(4, 0.012).requires_grad_(True)  # just outside the 1 cm tolerance
  r = straight_through_reward(s, tau=5e-3)
  assert torch.equal(r, B.baoding_reward(s)) and (r < 1).all(), "no bonus outside the tolerance"
  dense = torch.autograd.grad(B.baoding_reward(s).sum(), s, retain_graph=True)[0]
  full = torch.autograd.grad(r.sum(), s)[0]
  z = B.BALL_1_POS.start + 2
  assert (full[:, z] < 10 * dense[:, z]).all() and (dense[:, z] < 0).all()


def test_step_pays_bonus_once_and_swaps_goals():
  env = make_env()
  for p in env.dynamics.mlp[-1].parameters():
    torch.nn.init.zeros_(p)  # zero velocity change: balls stay put
  env.reset(start(states(3, 0.0)))
  obs, r1, term = env.step(torch.zeros(3, 20))
  assert torch.allclose(r1, torch.full((3,), env.max_step_reward)) and (term < 1e-3).all()
  assert torch.allclose(obs["critic"][:, B.GOAL_1], torch.tensor(B.GOAL_POS_2))
  _, r2, _ = env.step(torch.zeros(3, 20))
  assert (r2 < 0.2 * B.DT).all(), "goals have moved away, no second bonus"


def test_actor_critic_update_runs():
  torch.manual_seed(0)
  env = make_env()
  actor, critic = StateMLP(D, (32, 32, 32), 20, True), StateMLP(D, (32, 32), 1, False)
  cfg = ActorCriticPolicyLearnerCfg(batch_size=64, horizon=4)
  learner = ActorCriticPolicyLearner(actor, critic, env, cfg)
  before = [p.detach().clone() for p in actor.parameters()]
  out = learner.update([start(states(64, 0.02) + 0.001 * torch.randn(64, D))])
  assert all(v.isfinite() for v in out.values()) and out["Policy/grad_norm"] > 0
  assert any((p != q).any() for p, q in zip(actor.parameters(), before, strict=True))
