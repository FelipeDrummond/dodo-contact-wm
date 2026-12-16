"""Windows that run into an episode end: the true final state is a target, what follows is masked."""

import torch
from tensordict import TensorDict

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from dodo_contact_wm.supermimic.models import Dynamics
from dodo_contact_wm.supermimic.replay_buffer import FieldSpec, ReplayBuffer


def make_buffer(steps: int, life: int, size: int) -> ReplayBuffer:
  """One env counting up; every ``life``-th step ends an episode at state +0.5 and resets to a new integer."""
  flag = FieldSpec(dtype=torch.bool)
  buf = ReplayBuffer({"state": FieldSpec(1), "next_state": FieldSpec(1), "terminated": flag, "truncated": flag}, size, 1)
  for i in range(steps):
    done = i % life == life - 1
    nxt = i + (0.5 if done else 1.0)
    buf.insert(TensorDict({"state": torch.tensor([[float(i)]]), "next_state": torch.tensor([[nxt]]),
                           "terminated": torch.tensor([done]), "truncated": torch.tensor([False])}, batch_size=[1]))
  return buf


def test_window_reaches_true_terminal_state_then_masks():
  for steps in (20, 37):  # partly filled, wrapped
    w = make_buffer(steps, life=3, size=25).sample_masked(6, 4000)
    s, valid = w["state"][..., 0], w["valid"]
    assert s.shape == (4000, 6) and valid.shape == (4000, 6)
    start = s[:, 0].long()
    to_end = 3 - start % 3  # transitions left in this life, the last one included
    assert torch.equal(valid.sum(1), to_end.clamp(max=5))
    last = s[torch.arange(4000), to_end]
    assert torch.equal(last, start + to_end - 0.5)
    oldest = max(0, steps - 25)
    assert set(start.tolist()) == set(range(oldest, steps - 4))  # every start, however close to a drop


def test_recent_windows_start_among_the_newest():
  for steps in (20, 37):
    w = make_buffer(steps, life=3, size=25).sample_masked(6, 4000, recent=3)
    assert set(w["state"][:, 0, 0].long().tolist()) == set(range(steps - 7, steps - 4))


def test_masked_targets_do_not_affect_the_update():
  def update(fill: float) -> torch.Tensor:
    torch.manual_seed(0)
    rep = B.BaodingRepresentation()
    dyn = Dynamics(rep, 20, 1, torch.ones(20), torch.zeros(20), (32, 32))
    learner = WorldModelLearner(dyn, rep, WorldModelLearnerCfg(num_batches=1, batch_size=8, horizon=5))
    state, valid = torch.randn(8, 5, rep.full_state_dim), torch.ones(8, 5, dtype=torch.bool)
    valid[:4, 2:] = False
    state[:4, 3:] = fill
    td = TensorDict({"state": state, "action": torch.zeros(8, 5, 20), "sim_ctx": torch.zeros(8, 5, 1), "valid": valid},
                    batch_size=[8, 5])
    learner.update([td])
    return torch.cat([p.detach().flatten() for p in dyn.parameters()])

  assert torch.equal(update(0.0), update(100.0))
