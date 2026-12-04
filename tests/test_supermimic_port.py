"""CPU tests for the ported SuperMimic core on a toy linear system x' = A x + B u."""

import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from dodo_contact_wm.supermimic.learners.policy_learner import (
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from dodo_contact_wm.supermimic.learners.wm_learner import (
  WorldModelLearner,
  WorldModelLearnerCfg,
)
from dodo_contact_wm.supermimic.models import Dynamics
from dodo_contact_wm.supermimic.replay_buffer import FieldSpec, ReplayBuffer

NX, NU, NE = 4, 2, 64  # state dim, action dim, parallel envs


class LinearRep(nn.Module):
  """Full state = rep state; no aux state; the MLP predicts the state change."""

  dt, rep_state_dim, prediction_dim = 0.02, NX, NX
  nominal_errors = {"x": 0.1}

  def represent(self, full_state):
    return full_state

  def extract_aux_state(self, full_state):
    return full_state[..., :0]

  def apply_prediction(self, aux_state, rep_state, prediction, dt):
    return aux_state, rep_state + prediction

  def loss_blocks(self, rep_state, aux_state):
    return {"x": rep_state}


def true_system(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
  g = torch.Generator().manual_seed(seed)
  A = torch.eye(NX) + 0.05 * torch.randn(NX, NX, generator=g)
  B = 0.1 * torch.randn(NX, NU, generator=g)
  return A, B


def collect(steps: int, episode_len: int, seed: int = 0) -> ReplayBuffer:
  """Random-action rollouts of the true system; episodes end every ``episode_len``."""
  A, B = true_system()
  schema = {
    "state": FieldSpec(NX),
    "action": FieldSpec(NU),
    "sim_ctx": FieldSpec(1),
    "t": FieldSpec(dtype=torch.long),
    "terminated": FieldSpec(dtype=torch.bool),
    "truncated": FieldSpec(dtype=torch.bool),
  }
  buf = ReplayBuffer(schema, buffer_size=steps, num_envs=NE)
  g = torch.Generator().manual_seed(seed)
  x = torch.randn(NE, NX, generator=g)
  for t in range(steps):
    u = torch.rand(NE, NU, generator=g) * 2 - 1
    done = torch.full((NE,), (t + 1) % episode_len == 0)
    buf.insert(TensorDict({
      "state": x, "action": u, "sim_ctx": torch.zeros(NE, 1),
      "t": torch.full((NE,), t), "terminated": done, "truncated": torch.zeros(NE, dtype=torch.bool),
    }, batch_size=[NE]))
    x = x @ A.T + u @ B.T
    x = torch.where(done[:, None], torch.randn(NE, NX, generator=g), x)
  return buf


def make_dynamics() -> Dynamics:
  return Dynamics(LinearRep(), NU, sim_ctx_dim=1, action_scale=torch.ones(NU),
                  action_offset=torch.zeros(NU), hidden_dims=(64, 64))


def test_buffer_windows_stay_in_one_episode():
  torch.manual_seed(0)
  L, episode_len = 8, 20
  buf = collect(steps=100, episode_len=episode_len)
  w = buf.sample(sequence_length=L, batch_size=4096)
  t = w["t"]  # (B, L)
  assert (t[:, 1:] - t[:, :-1] == 1).all(), "window is not consecutive in time"
  # A done may only sit on the window's last frame.
  assert not w["terminated"][:, :-1].any()
  assert ((t[:, 0] // episode_len) == (t[:, -1] // episode_len)).all()


def test_wm_learner_fits_linear_system():
  torch.manual_seed(0)
  buf = collect(steps=200, episode_len=50)
  rep, dyn = LinearRep(), make_dynamics()
  cfg = WorldModelLearnerCfg(lr=1e-3, num_batches=4, batch_size=256, horizon=8)
  learner = WorldModelLearner(dyn, rep, cfg)
  data = buf.sample(1, NE * 200)
  learner.update_normalization(data["state"], data["action"])

  losses = []
  for _ in range(300):
    stats = learner.update([buf.sample(cfg.horizon, cfg.batch_size) for _ in range(cfg.num_batches)])
    losses.append(stats["Loss/x"].item())
  print(f"state MSE: first {losses[0]:.2e}, last {losses[-1]:.2e}")
  # 8-step open-loop MSE drops >1000x (it keeps falling with more updates: ~2e-4 at 600).
  assert losses[-1] < 1e-3 * losses[0]


class ToyWMEnv:
  """Imagined env for the policy learner: reward -|x|^2, never terminates."""

  def __init__(self, dynamics: Dynamics):
    self.dynamics, self.representation, self.max_step_reward = dynamics, LinearRep(), 0.0

  def _obs(self):
    return TensorDict({"critic": self.x}, batch_size=self.x.shape[:1])

  def reset(self, batch):
    self.x, self.ctx = batch["state"], batch["sim_ctx"]
    return self._obs()

  def step(self, actions):
    aux, self.x = self.dynamics(self.x, actions, self.x[:, :0], self.ctx)
    reward = -(self.x**2).sum(-1)
    return self._obs(), reward, torch.zeros_like(reward)


class Policy(nn.Module):
  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(nn.Linear(NX, 32), nn.Tanh(), nn.Linear(32, NU), nn.Tanh())

  def forward(self, obs):
    return self.net(obs["critic"])


@pytest.fixture(scope="module")
def trained_dynamics() -> Dynamics:
  torch.manual_seed(0)
  buf = collect(steps=200, episode_len=50)
  dyn = make_dynamics()
  learner = WorldModelLearner(dyn, LinearRep(), WorldModelLearnerCfg(lr=1e-3, batch_size=256))
  data = buf.sample(1, NE * 200)
  learner.update_normalization(data["state"], data["action"])
  for _ in range(100):
    learner.update([buf.sample(8, 256) for _ in range(4)])
  return dyn


def test_policy_learner_improves_imagined_return(trained_dynamics):
  torch.manual_seed(0)
  policy = Policy()
  cfg = BpttPolicyLearnerCfg(lr=3e-3, batch_size=256, horizon=16, gamma=0.99)
  learner = BpttPolicyLearner(policy, ToyWMEnv(trained_dynamics), cfg)
  start = TensorDict({"state": torch.randn(cfg.batch_size, NX),
                      "sim_ctx": torch.zeros(cfg.batch_size, 1)}, batch_size=[cfg.batch_size])

  w0 = [p.detach().clone() for p in policy.parameters()]
  rewards = []
  for k in range(60):
    stats = learner.update([start])
    if k == 0:
      assert stats["Policy/grad_norm"] > 0, "no gradient reached the policy"
    rewards.append(stats["Policy/reward"].item())
  assert all((p != q).any() for p, q in zip(policy.parameters(), w0, strict=True))
  # The world model stays frozen during policy updates.
  assert not any(p.requires_grad for p in trained_dynamics.parameters())
  print(f"imagined reward: first {rewards[0]:.3f}, last {rewards[-1]:.3f}")
  assert rewards[-1] > rewards[0]
