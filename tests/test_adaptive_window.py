"""The adaptive imagination window (LAT-52)."""

import copy

import torch
from tensordict import TensorDict

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.roto.adaptive_window import AdaptiveWindowPolicyLearner, divergence_labels
from dodo_contact_wm.roto.baoding_wm_env import BaodingWMEnv, StateMLP
from dodo_contact_wm.roto.real_critic import RealCriticPolicyLearner
from dodo_contact_wm.supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from dodo_contact_wm.supermimic.models import Dynamics

D = B.JOINT_OFFSET + 2 * B.SHADOW_NUM_JOINTS


def test_labels_stay_on_after_ball_error_or_unseen_drop():
  real = torch.zeros(3, 4, D)
  real[..., B.BALL_1_POS.start + 2] = real[..., B.BALL_2_POS.start + 2] = 0.5  # above the fall height
  real[..., B.BALL_2_POS.start] = 0.04  # balls touching, nobody dropped
  pred = real.clone()
  pred[0, 1, B.BALL_1_POS.start] += 0.05  # ball error of 2.5 cm at step 1 only
  term = torch.zeros(3, 4, dtype=torch.bool)
  term[1, 2] = True  # real drop at step 2, the model keeps the balls
  term[2, 2] = True
  pred[2, 2, B.BALL_2_POS.start] = 0.04 + 0.2  # the model drops them too
  pred[2, 2, B.BALL_1_POS.start] = 0.0
  real[2, 2] = pred[2, 2]
  assert divergence_labels(pred, real, term, 0.02).tolist() == [[False, True, True, True], [False, False, True, True], [False] * 4]


def learners(bias: float):
  torch.manual_seed(0)
  rep = B.BaodingRepresentation()
  env = BaodingWMEnv(Dynamics(rep, 20, 1, torch.ones(20), torch.zeros(20), (32, 32, 32)), rep)
  actor, critic = StateMLP(D, (32, 32, 32), 20, True), StateMLP(D, (32, 32), 1, False)
  with torch.no_grad():
    critic.mlp[-1].bias.fill_(3.0)
  cfg = ActorCriticPolicyLearnerCfg(batch_size=64, horizon=6)
  base = RealCriticPolicyLearner(copy.deepcopy(actor), critic, env, cfg)
  adaptive = AdaptiveWindowPolicyLearner(copy.deepcopy(actor), critic, env, cfg, state_dim=D, num_actions=20)
  with torch.no_grad():
    adaptive.classifier.mlp[-1].weight.zero_()
    adaptive.classifier.mlp[-1].bias.fill_(bias)
  start = TensorDict({"state": 0.01 * torch.randn(64, D), "sim_ctx": torch.zeros(64, 1)}, batch_size=[64])
  return base, adaptive, start


def test_never_stopping_matches_the_fixed_window():
  base, adaptive, start = learners(-50.0)
  ours, theirs = adaptive._train_batch(start), base._train_batch(start)
  assert torch.allclose(ours["return"], theirs["return"], rtol=1e-5)
  assert ours["window"] == 6


def test_stopping_at_once_is_the_critic_at_the_start():
  _, adaptive, start = learners(50.0)
  want = adaptive.critic(start["state"]).squeeze(-1).mean()
  out = adaptive._train_batch(start)
  assert torch.allclose(out["return"], want) and out["window"] == 0


def test_fit_divergence_runs_on_masked_windows():
  _, adaptive, _ = learners(0.0)
  L = 9
  state = 0.01 * torch.randn(128, L, D)
  w = TensorDict({"state": state, "action": torch.zeros(128, L, 20), "sim_ctx": torch.zeros(128, L, 1),
                  "terminated": torch.zeros(128, L, dtype=torch.bool), "valid": torch.ones(128, L, dtype=torch.bool)}, batch_size=[128, L])
  stats = adaptive.fit_divergence(w)
  assert torch.isfinite(stats["Divergence/loss"]) and 0 <= stats["Divergence/label_rate"] <= 1
