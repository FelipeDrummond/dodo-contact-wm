"""SuperMimic's actor-critic learner with the value critic fitted to real transitions.

SuperMimic fits the critic to the imagined rollouts, so it inherits what the world model gets
wrong: on Baoding it rates states just before a drop as good ones (docs/decisions.md, LAT-51).
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.supermimic.learners.learner_utils import _optimize_step
from dodo_contact_wm.supermimic.learners.policy_learner import ActorCriticPolicyLearner


def td_lambda_returns(values: torch.Tensor, next_values: torch.Tensor, rewards: torch.Tensor, terminated: torch.Tensor,
                      truncated: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
  """TD(lambda) returns of contiguous real steps, all (B, L). Windows may span several episodes.

  ``next_values`` are of the true next states (final ones on done steps). A drop is worth nothing
  afterwards; a time-out bootstraps from its final state.
  """
  returns, advantage = torch.empty_like(values), 0.0
  for t in reversed(range(values.shape[1])):
    delta = rewards[:, t] + gamma * ~terminated[:, t] * next_values[:, t] - values[:, t]
    advantage = delta + gamma * lam * ~(terminated | truncated)[:, t] * advantage
    returns[:, t] = values[:, t] + advantage
  return returns


class RealCriticPolicyLearner(ActorCriticPolicyLearner):
  """Call ``fit_critic`` on real windows before each ``update``, which then only trains the actor."""

  def _fit_critic(self, rollout: list[TensorDict], last_obs: TensorDict) -> dict[str, torch.Tensor]:
    del rollout, last_obs
    return {}

  def fit_critic(self, w: TensorDict) -> torch.Tensor:
    """Same schedule as SuperMimic's: 5 epochs of 4 minibatches. ``w``: (B, L) contiguous real steps."""
    scored = torch.cat([w["state"][..., : B.AUX_DIM], w["next_state"][..., B.AUX_DIM :]], dim=-1)
    reward = B.baoding_reward(scored) * B.DT
    with torch.no_grad():
      returns = td_lambda_returns(self.critic(w["state"]).squeeze(-1), self.critic(w["next_state"]).squeeze(-1), reward,
                                  w["terminated"], w["truncated"], self.cfg.gamma, self.cfg.lam)
    obs, returns = w["state"].flatten(0, 1), returns.flatten().clamp(max=self._v_max)
    perm = torch.randperm(len(returns) // 4 * 4, device=returns.device)
    self.critic.requires_grad_(True)
    losses = []
    for _ in range(5):
      for idx in perm.view(4, -1):
        loss = (returns[idx] - self.critic(obs[idx]).squeeze(-1)).pow(2).mean()
        _optimize_step(self.critic_optimizers, loss, self.critic.parameters(), max_norm=1.0)
        losses.append(loss.detach())
    return torch.stack(losses).mean()
