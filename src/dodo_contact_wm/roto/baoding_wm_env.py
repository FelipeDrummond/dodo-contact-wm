"""Imagined Baoding env and the M0 actor / critic for SuperMimic's policy learners.

M0's policy sees the full simulator state (SuperMimic's ``actor_obs="rep_state"``), so no
contact predictor is needed. Rewards are scaled by dt, as in SuperMimic.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.supermimic.models import Dynamics, _CudaGraphNormalization, build_mlp


def straight_through_reward(state: torch.Tensor, tau: float) -> torch.Tensor:
  """RoTO's exact reward, with the gradient of its smooth version.

  A smooth bonus *value* would pay a policy for hovering just outside the tolerance every step,
  more than it earns by reaching the goal, which switches it.
  """
  smooth = B.baoding_reward(state, goal_bonus="smooth", tau=tau)
  return B.baoding_reward(state).detach() + (smooth - smooth.detach())


class BaodingWMEnv:
  """``WorldModelEnv`` for Shadow Baoding. Observation ``"critic"``: the full state (B, D)."""

  def __init__(self, dynamics: Dynamics, representation: B.BaodingRepresentation, tau: float = 5e-3,
               termination_softness: float = 0.01):
    self.dynamics, self.representation = dynamics, representation
    self.tau, self.termination_softness = tau, termination_softness
    self.max_step_reward = (2 * B.DENSE_SCALE + B.GOAL_BONUS) * representation.dt

  def _obs(self) -> TensorDict:
    state = torch.cat([self.aux_state, self.rep_state], dim=-1)
    return TensorDict({"critic": state}, batch_size=state.shape[:1], device=state.device)

  def reset(self, batch: TensorDict) -> TensorDict:
    self.aux_state = self.representation.extract_aux_state(batch["state"]).detach()
    self.rep_state = self.representation.represent(batch["state"]).detach()
    self.sim_ctx = batch["sim_ctx"]
    return self._obs()

  def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    aux = self.aux_state
    self.aux_state, self.rep_state = self.dynamics(self.rep_state, actions, aux, self.sim_ctx)
    scored = torch.cat([aux, self.rep_state], dim=-1)  # RoTO scores against the pre-update goals
    reward = straight_through_reward(scored, self.tau) * self.representation.dt
    return self._obs(), reward, B.baoding_term_prob(scored, self.termination_softness)


class StateMLP(nn.Module):
  """Normalised full state -> MLP. ``squash`` bounds the output to RoTO's action range [-1, 1]."""

  def __init__(self, state_dim: int, hidden_dims: tuple[int, ...], output_dim: int, squash: bool):
    super().__init__()
    self.normalizer = _CudaGraphNormalization(state_dim)
    self.mlp = build_mlp(state_dim, hidden_dims, output_dim)
    self.squash = squash

  def forward(self, obs: TensorDict | torch.Tensor) -> torch.Tensor:
    x = obs if isinstance(obs, torch.Tensor) else obs["critic"]  # the learner calls critics with a tensor
    y = self.mlp(self.normalizer(x))
    return torch.tanh(y) if self.squash else y
