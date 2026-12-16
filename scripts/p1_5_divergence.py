"""When and where does the world model split from reality, and can that be predicted? (LAT-51, offline)

Reads outputs/p1_5/rollouts/<run>.pt (scripts/roto_supermimic_eval.py --record_dir) and
outputs/p1_5/<run>/checkpoint.pt. "Replay" feeds the model the real actions; "imagined" lets the policy act
on the model's own states, as in policy training. Both start from real states.

An imagined rollout has diverged once its mean ball error exceeds --thr, or once the real balls have dropped
and the imagined ones have not. The critic is an MLP that sees only what is available in imagination (state,
action, step) and is tested on envs it was not trained on.

  uv run python scripts/p1_5_divergence.py fix_r64_p1 fix_r16_p4 short_r64_p1
"""

import argparse
import json
import logging
from pathlib import Path

import torch
import torch.nn as nn

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.roto.baoding_wm_env import StateMLP
from dodo_contact_wm.supermimic.models import Dynamics

log = logging.getLogger("divergence")
H = 32
LEADS = (1, 2, 4, 8, 16, 32)


def fell(s: torch.Tensor) -> torch.Tensor:
  return (s[..., [B.BALL_1_POS.start + 2, B.BALL_2_POS.start + 2]] < B.BALL_FALL_Z).any(-1)


def apart(s: torch.Tensor) -> torch.Tensor:
  return (s[..., B.BALL_1_POS] - s[..., B.BALL_2_POS]).norm(dim=-1) >= B.BALL_DIST_TERMINATE


def ball_err(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  return (a - b)[..., B.BALL_POS].unflatten(-1, (2, 3)).norm(dim=-1).mean(-1)


@torch.no_grad()
def rollout(dyn, start: torch.Tensor, act, steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Predicted states (M, steps, D), the actions (M, steps, 20) and goal switches (M, steps)."""
  out, actions, switches = [], [], []
  state, ctx = start, start.new_zeros(len(start), 1)
  for k in range(steps):
    a = act(k, state)
    aux, rep = dyn(state[:, B.AUX_DIM :], a, state[:, : B.AUX_DIM], ctx)
    switches.append(B.baoding_reward(torch.cat([state[:, : B.AUX_DIM], rep], -1)) > 5)
    state = torch.cat([aux, rep], -1)
    out.append(state)
    actions.append(a)
  return torch.stack(out, 1), torch.stack(actions, 1), torch.stack(switches, 1)


def auc(score: torch.Tensor, label: torch.Tensor) -> float:
  score, label = score.double().cpu(), label.cpu()
  _, inv, n = score.unique(return_inverse=True, return_counts=True)
  rank = (n.cumsum(0) - (n - 1) / 2)[inv]  # ties share their mean rank
  p, q = label.sum().item(), (~label).sum().item()
  return (rank[label].sum().item() - p * (p + 1) / 2) / (p * q) if p * q else float("nan")


def fit_critic(x: torch.Tensor, y: torch.Tensor, steps: int = 3000) -> nn.Module:
  net = nn.Sequential(nn.Linear(x.shape[1], 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1)).to(x.device)
  opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
  for _ in range(steps):
    i = torch.randint(len(x), (4096,), device=x.device)
    loss = nn.functional.binary_cross_entropy_with_logits(net(x[i]).squeeze(-1), y[i].float())
    opt.zero_grad()
    loss.backward()
    opt.step()
  return net.eval()


def analyse(run: str, thr: float, device: str) -> dict:
  data = torch.load(f"outputs/p1_5/rollouts/{run}.pt")
  ckpt = torch.load(f"outputs/p1_5/{run}/checkpoint.pt", map_location=device, weights_only=False)
  rep = B.BaodingRepresentation().to(device)
  dyn = Dynamics(rep, 20, 1, torch.ones(20), torch.zeros(20), (2048, 2048, 2048)).to(device)
  actor = StateMLP(rep.full_state_dim, (2048, 1024, 512, 256), 20, squash=True).to(device)
  dyn.load_state_dict(ckpt["dynamics"])
  actor.load_state_dict(ckpt["actor"])
  dyn.eval()
  actor.eval()
  E, T, N = data["terminated"].shape
  # steps since the episode began, 0 on its first step
  age = torch.zeros(E, T, N, dtype=torch.long)
  for t in range(1, T):
    age[:, t] = (age[:, t - 1] + 1) * ~(data["terminated"] | data["truncated"])[:, t - 1]
  res: dict = {}

  # 1 + 2: replay the real actions from d steps before each real drop
  e, t, n = data["terminated"].nonzero(as_tuple=True)
  final = data["next_state"][e, t, n]
  res["drops"] = {"n": len(e), "fell": fell(final).float().mean().item(), "apart": apart(final).float().mean().item()}
  assert (fell(final) | apart(final)).all()
  res["replay"] = {}
  for d in LEADS:
    ok = age[e, t, n] >= d - 1
    ee, tt, nn_ = e[ok], t[ok] - d + 1, n[ok]
    acts = torch.stack([data["action"][ee, tt + k, nn_] for k in range(d)], 1).to(device)
    pred, _, _ = rollout(dyn, data["state"][ee, tt, nn_].to(device), lambda k, _, acts=acts: acts[:, k], d)
    seen, f = (fell(pred) | apart(pred)).any(1).cpu(), final[ok]
    res["replay"][d] = {"n": int(ok.sum()), "seen": seen.float().mean().item(),
                        "seen_if_fell": seen[fell(f)].float().mean().item(), "seen_if_apart": seen[apart(f)].float().mean().item(),
                        "err_mm": 1000 * ball_err(pred[:, -1].cpu(), f).mean().item()}

  # 3: the policy acts in imagination, from real states 8 steps apart
  ee, tt, nn_ = (g.flatten() for g in torch.meshgrid(torch.arange(E), torch.arange(0, T - H + 1, 8), torch.arange(N), indexing="ij"))
  k = torch.arange(H)
  real = data["next_state"][ee[:, None], tt[:, None] + k, nn_[:, None]]
  r_state = data["state"][ee[:, None], tt[:, None] + k, nn_[:, None]]
  term = data["terminated"][ee[:, None], tt[:, None] + k, nn_[:, None]]
  ended = term | data["truncated"][ee[:, None], tt[:, None] + k, nn_[:, None]]
  over = ended.long().cumsum(1) - ended.long() > 0  # after the real episode end
  r_drop = (term & ~over).long().cumsum(1) > 0
  r_switch = (B.baoding_reward(torch.cat([r_state[..., : B.AUX_DIM], real[..., B.AUX_DIM :]], -1)) > 5) & ~over
  chunks = [rollout(dyn, s.to(device), lambda _, s: actor(s), H) for s in r_state[:, 0].split(8192)]
  pred, acts, i_switch = (torch.cat([c[j].cpu() for c in chunks]) for j in range(3))
  i_dropped = (fell(pred) | apart(pred)).long().cumsum(1) > 0
  i_alive = i_dropped.long().cumsum(1) <= 1  # up to and including the imagined drop
  err = ball_err(pred, real)
  div = (((err > thr) & ~over) | (r_drop & ~i_dropped)).long().cumsum(1) > 0
  i_switch &= i_alive
  # an imagined switch is real if the same real rollout also switches within 3 steps of it
  near = nn.functional.max_pool1d(r_switch.float()[:, None], 7, 1, 3)[:, 0] > 0
  res["imagined"] = {
    "diverged_by": {s: div[:, s - 1].float().mean().item() for s in LEADS},
    "switches_per_rollout": i_switch.float().sum(1).mean().item(), "real_switches_per_rollout": r_switch.float().sum(1).mean().item(),
    "switches_also_real": (near & i_switch).sum().item() / max(i_switch.sum().item(), 1),
    "fake_switches_after_divergence": (i_switch & ~near & div).sum().item() / max((i_switch & ~near).sum().item(), 1),
    "real_switches_before_divergence": (r_switch & ~div).sum().item() / max(r_switch.sum().item(), 1),
    "real_drops_before_divergence": ((term & ~over) & ~div).sum().item() / max((term & ~over).sum().item(), 1)}

  # 4: a critic on imagined (state, action, step) predicting "diverged by now"
  use = i_alive & ~(over & ~r_drop)  # not past a time-out
  frac = (k / H).expand(len(pred), H)[..., None]
  x = torch.cat([pred, acts, frac], -1)
  test = nn_ >= 3 * N // 4
  xtr, ytr = x[~test][use[~test]], div[~test][use[~test]]
  mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
  net = fit_critic(((xtr - mu) / sd).to(device), ytr.to(device))
  with torch.no_grad():
    p = torch.cat([net(((c - mu) / sd).to(device)).squeeze(-1).sigmoid().cpu() for c in x[test].split(4096)])
  d_te, u_te = div[test], use[test]
  res["critic"] = {"auc": auc(p[u_te], d_te[u_te]), "auc_step_only": auc(frac[test][..., 0][u_te], d_te[u_te]),
                   "auc_at_step": {s: auc(p[:, s - 1][u_te[:, s - 1]], d_te[:, s - 1][u_te[:, s - 1]]) for s in (4, 8, 16, 32)}}
  sw, fake = i_switch[test], (i_switch & ~near)[test]
  drop_now, res["cutoffs"] = (term & ~over)[test], {}
  rules = {"no_cut": torch.ones_like(u_te), "fixed_8": (k < 8).expand_as(u_te), "fixed_16": (k < 16).expand_as(u_te),
           "critic_0.5": (p > 0.5).long().cumsum(1) == 0, "critic_0.2": (p > 0.2).long().cumsum(1) == 0, "oracle": ~d_te}
  for name, keep in rules.items():
    res["cutoffs"][name] = {"mean_steps": (keep & i_alive[test]).float().sum(1).mean().item(),
                            "fake_kept": (fake & keep).sum().item() / max(fake.sum().item(), 1),
                            "true_kept": (sw & ~fake & keep).sum().item() / max((sw & ~fake).sum().item(), 1),
                            "diverged_steps_kept": (d_te & keep & u_te).sum().item() / max((keep & u_te).sum().item(), 1),
                            "real_drops_in_window": (drop_now & keep).sum().item() / max(drop_now.sum().item(), 1)}
  return res


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(message)s")
  parser = argparse.ArgumentParser()
  parser.add_argument("runs", nargs="+")
  parser.add_argument("--thr", type=float, default=0.02, help="metres")
  parser.add_argument("--device", default="mps")
  parser.add_argument("--out", default="outputs/p1_5/divergence.json")
  args = parser.parse_args()
  torch.manual_seed(0)
  results = {}
  for run in args.runs:
    results[run] = analyse(run, args.thr, args.device)
    log.info("%s %s", run, json.dumps(results[run], indent=1))
  Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
  main()
