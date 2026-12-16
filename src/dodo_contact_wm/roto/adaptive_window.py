"""Adaptive imagination window: stop each imagined rollout where the world model has left reality (LAT-52).

A classifier sees what is available in imagination (predicted state, action, step) and predicts whether the
rollout has diverged by then. It is fitted to the newest real windows, replaying their actions through the
model: diverged once the mean ball error exceeds ``thr`` metres, or once the real balls dropped and the
predicted ones did not. In policy training, a rollout stops at the first step judged diverged: that step's
reward is dropped and the real-data critic values the last state before it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.roto.baoding_wm_env import StateMLP
from dodo_contact_wm.roto.real_critic import RealCriticPolicyLearner
from dodo_contact_wm.supermimic.learners.learner_utils import _optimize_step, graph_state


def ball_err(pred: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
  """Mean Euclidean error of the two balls, in metres. (..., D) -> (...)."""
  return (pred - real)[..., B.BALL_POS].unflatten(-1, (2, 3)).norm(dim=-1).mean(-1)


def divergence_labels(pred: torch.Tensor, real: torch.Tensor, terminated: torch.Tensor, thr: float) -> torch.Tensor:
  """(B, K) "diverged by step k": predicted states ``pred`` against the real outcomes ``real``, both (B, K, D)."""
  pred_dropped = (B.baoding_term_prob(pred, 1e-6) > 0.5).long().cummax(1).values.bool()
  return ((ball_err(pred, real) > thr) | (terminated & ~pred_dropped)).long().cummax(1).values.bool()


class AdaptiveWindowPolicyLearner(RealCriticPolicyLearner):
  """``RealCriticPolicyLearner`` whose imagined rollouts end where ``fit_divergence``'s classifier says they diverged."""

  def __init__(self, *args, state_dim: int, num_actions: int, thr: float = 0.02, p_stop: float = 0.5, **kwargs):
    super().__init__(*args, **kwargs)
    device = next(self.critic.parameters()).device
    self.classifier = StateMLP(state_dim + num_actions + 1, (256, 256), 1, squash=False).to(device)
    self.classifier_optimizer = torch.optim.Adam(self.classifier.parameters(), lr=1e-3)
    self.thr, self.p_stop = thr, p_stop

  def _features(self, state: torch.Tensor, action: torch.Tensor, step: torch.Tensor | int) -> torch.Tensor:
    """``step``: (..., 1) or one int, made on the device (a captured update cannot copy from the host)."""
    step = state.new_full((*state.shape[:-1], 1), float(step)) if isinstance(step, int) else step.to(state.dtype)
    return torch.cat([state, action, step / self.cfg.horizon], -1)

  def fit_divergence(self, w: TensorDict, minibatches: int = 4) -> dict[str, torch.Tensor]:
    """One pass over ``w``, a ``ReplayBuffer.sample_masked`` batch (B, L), replayed with its real actions."""
    dyn, rep = self.wm_env.dynamics, self.wm_env.representation
    with torch.no_grad():
      dyn.eval()
      state, preds = w["state"][:, 0], []
      for k in range(w.shape[1] - 1):
        aux, r = dyn(rep.represent(state), w["action"][:, k], rep.extract_aux_state(state), w["sim_ctx"][:, 0])
        state = torch.cat([aux, r], -1)
        preds.append(state)
      pred = torch.stack(preds, 1)
      label = divergence_labels(pred, w["state"][:, 1:], w["terminated"][:, :-1], self.thr)
      valid = w["valid"][:, :-1]
      step = torch.arange(1, pred.shape[1] + 1, device=pred.device)[:, None].expand(*pred.shape[:2], 1)
      x, y = self._features(pred, w["action"][:, :-1], step)[valid], label[valid].float()
      self.classifier.normalizer.train()
      self.classifier.normalizer.update(x)
      self.classifier.normalizer.eval()
    self.classifier.requires_grad_(True)
    losses = []
    for idx in torch.randperm(len(y) // minibatches * minibatches, device=y.device).view(minibatches, -1):
      loss = nn.functional.binary_cross_entropy_with_logits(self.classifier(x[idx]).squeeze(-1), y[idx])
      self.classifier_optimizer.zero_grad(set_to_none=True)
      loss.backward()
      self.classifier_optimizer.step()
      losses.append(loss.detach())
    self.classifier.requires_grad_(False)
    return {"Divergence/loss": torch.stack(losses).mean(), "Divergence/label_rate": y.mean()}

  def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
    cfg = self.cfg
    self.critic.requires_grad_(False)
    obs = self.wm_env.reset(start)
    ret, survival = 0.0, 1.0
    active = torch.ones(obs.batch_size, dtype=torch.bool, device=obs.device)
    window = torch.zeros(obs.batch_size, device=obs.device)
    for t in range(cfg.horizon):
      with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
        actions = self._rollout_actor(obs).float()
      next_obs, reward, term_prob = self.wm_env.step(actions)
      with torch.no_grad():
        p = self.classifier(self._features(next_obs["critic"], actions, t + 1)).squeeze(-1).sigmoid()
      keep = active & (p < self.p_stop)
      value = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
      ret = ret + cfg.gamma**t * survival * (keep * reward + (active & ~keep) * value)
      window = window + keep
      survival, active, obs = survival * (1 - term_prob), keep, next_obs
    value = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
    ret = ret + cfg.gamma**cfg.horizon * survival * active * value
    loss = -ret.mean()
    grad_norm = _optimize_step(self.actor_optimizers, loss, self.actor_params, 1.0, cfg.grad_clip_value)
    return {"return": ret.mean().detach(), "grad_norm": grad_norm, "window": window.mean()}

  def _graph_state(self) -> list[torch.Tensor]:
    return super()._graph_state() + graph_state([self.classifier], [])
