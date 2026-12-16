"""The value critic fitted to real transitions (LAT-51)."""

import torch
from tensordict import TensorDict

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.roto.baoding_wm_env import BaodingWMEnv, StateMLP
from dodo_contact_wm.roto.real_critic import RealCriticPolicyLearner, td_lambda_returns
from dodo_contact_wm.supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from dodo_contact_wm.supermimic.models import Dynamics
from dodo_contact_wm.supermimic.replay_buffer import FieldSpec, ReplayBuffer

D = B.JOINT_OFFSET + 2 * B.SHADOW_NUM_JOINTS


def test_td_lambda_stops_at_drops_and_bootstraps_at_timeouts():
  # steps: plain, drop, plain, time-out, plain. Every next state is worth 10, every state 7.
  r = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
  term = torch.tensor([[False, True, False, False, False]])
  trunc = torch.tensor([[False, False, False, True, False]])
  v, v_next = torch.full((1, 5), 7.0), torch.full((1, 5), 10.0)
  mc = td_lambda_returns(v, v_next.clone(), r, term, trunc, gamma=0.5, lam=0.0)
  assert torch.allclose(mc, torch.tensor([[6.0, 2.0, 8.0, 9.0, 10.0]]))  # r + gamma * v_next, or r at a drop
  v_next = torch.tensor([[7.0, 99.0, 7.0, 10.0, 10.0]])  # consistent with v inside an episode
  full = td_lambda_returns(v, v_next, r, term, trunc, gamma=0.5, lam=1.0)
  assert torch.allclose(full, torch.tensor([[1 + 0.5 * 2, 2.0, 3 + 0.5 * 9, 4 + 0.5 * 10, 5 + 0.5 * 10]]))


def test_sample_recent_is_contiguous_and_recent():
  flag = FieldSpec(dtype=torch.bool)
  buf = ReplayBuffer({"state": FieldSpec(1), "terminated": flag, "truncated": flag}, 50, 2)
  for i in range(73):
    no = torch.zeros(2, dtype=torch.bool)
    buf.insert(TensorDict({"state": torch.full((2, 1), float(i)), "terminated": no, "truncated": no}, batch_size=[2]))
  s = buf.sample_recent(8, 3000, recent=20)["state"][..., 0]
  assert (s[:, 1:] - s[:, :-1] == 1).all()
  assert set(s[:, 0].tolist()) == set(float(i) for i in range(53, 66))


def test_critic_learns_real_returns_and_policy_update_leaves_it_alone():
  torch.manual_seed(0)
  rep = B.BaodingRepresentation()
  env = BaodingWMEnv(Dynamics(rep, 20, 1, torch.ones(20), torch.zeros(20), (32, 32, 32)), rep)
  actor, critic = StateMLP(D, (32, 32, 32), 20, True), StateMLP(D, (64, 64), 1, False)
  learner = RealCriticPolicyLearner(actor, critic, env, ActorCriticPolicyLearnerCfg(batch_size=64, horizon=4, lr=1e-3))
  # a 12-step life: the last joint velocity counts down to the drop, reward is constant
  L, T = 12, 33
  phase = (torch.randint(L, (512, 1)) + torch.arange(T)) % L
  state = torch.zeros(512, T, D)
  state[..., -1] = phase / L
  nxt = state.clone()
  nxt[..., -1] = (phase + 1) / L
  w = TensorDict({"state": state, "next_state": nxt, "terminated": phase == L - 1, "truncated": torch.zeros(512, T, dtype=torch.bool)},
                 batch_size=[512, T])
  for _ in range(150):
    learner.fit_critic(w)
  r = B.baoding_reward(state[0, 0]) * B.DT
  left = torch.arange(L, 0, -1)
  want = r * (1 - 0.99**left) / 0.01
  probe = torch.zeros(L, D)
  probe[:, -1] = torch.arange(L) / L
  assert torch.allclose(critic(probe).squeeze(-1), want, atol=0.1 * want.max().item())
  before = [p.detach().clone() for p in critic.parameters()]
  learner.update([TensorDict({"state": state[:64, 0], "sim_ctx": torch.zeros(64, 1)}, batch_size=[64])])
  assert all(torch.equal(p, q) for p, q in zip(critic.parameters(), before, strict=True))
