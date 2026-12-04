"""What the ported learners need from a task.

SuperMimic's own implementations (``representations.py``, ``envs/world_model_env.py``)
are tied to mjlab and motion tracking. A RoTO task provides its own versions of these
two interfaces; the learners only use the members listed here.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

import torch
from tensordict import TensorDict

from dodo_contact_wm.supermimic.models import Dynamics


class StateRepresentation(Protocol):
  """Maps the simulator's full state to the world model's state and back.

  Implementations are ``nn.Module``s: the learners freeze them and capture their
  buffers.

  ``rep`` is what the dynamics MLP sees and predicts. ``aux`` is state the model
  does not predict directly but integrates (SuperMimic: root pose); it may be empty
  (width 0) for a fixed-base robot.
  """

  dt: float
  rep_state_dim: int
  prediction_dim: int
  # Loss group name -> nominal error. Each group's MSE is weighted 1 / error^2.
  nominal_errors: dict[str, float]

  def parameters(self) -> Iterator[torch.nn.Parameter]: ...

  def buffers(self) -> Iterator[torch.Tensor]: ...

  def eval(self) -> StateRepresentation: ...

  def requires_grad_(self, requires_grad: bool = True) -> StateRepresentation: ...

  def represent(self, full_state: torch.Tensor) -> torch.Tensor: ...

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor: ...

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """``(aux, rep, MLP output) -> (next_aux, next_rep)``."""
    ...

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    """Named channel groups for the loss; keys equal ``nominal_errors``'s."""
    ...


class WorldModelEnv(Protocol):
  """Imagined environment driven by a frozen ``Dynamics``.

  Reward and termination probability are differentiable functions of the
  predicted state. Observations must contain ``"critic"``.
  """

  dynamics: Dynamics
  representation: StateRepresentation
  # Upper bound on one step's reward; caps the critic's value estimate.
  max_step_reward: float

  def reset(self, batch: TensorDict) -> TensorDict: ...

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
    """``actions -> (next_obs, reward (B,), term_prob (B,))``."""
    ...
