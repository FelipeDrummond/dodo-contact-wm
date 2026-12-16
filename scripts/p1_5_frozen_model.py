"""Is the world model's blindness before drops a training problem? (LAT-51)

Takes a checkpoint of scripts/roto_supermimic.py and keeps training its world model on rollouts of its own,
now frozen, policy. Scores it on rollouts from another seed (--test) and on its training data.

``score`` replays the real actions from h steps before a moment k steps before a real drop, and asks the
checkpoint's (frozen) critic about the real and the predicted state at that moment. Values are in RoTO units.

  python scripts/p1_5_frozen_model.py --checkpoint <pt> --train <pt> --test <pt> --minutes 45 --out <dir>
"""

import argparse
import json
import logging
import time
from pathlib import Path

import torch

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.roto.baoding_wm_env import StateMLP
from dodo_contact_wm.supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from dodo_contact_wm.supermimic.models import Dynamics
from dodo_contact_wm.supermimic.replay_buffer import FieldSpec, ReplayBuffer

log = logging.getLogger("frozen_model")
HORIZONS = (1, 4, 8, 16, 32)
LEADS = (4, 8, 16, 24)  # steps before a real drop
FAR = 10**6


def load(path: str, device: str) -> ReplayBuffer:
  """Recorded rollouts (episodes, steps, envs, ...) as a full buffer with one row per episode and env."""
  d = {k: v.transpose(1, 2).flatten(0, 1).to(device) for k, v in torch.load(path).items()}
  rows, steps, dim = d["state"].shape
  flag = FieldSpec(dtype=torch.bool)
  buf = ReplayBuffer({"state": FieldSpec(dim), "next_state": FieldSpec(dim), "action": FieldSpec(20), "sim_ctx": FieldSpec(1),
                      "terminated": flag, "truncated": flag}, buffer_size=steps, num_envs=rows, device=device)
  for k, v in d.items():
    buf._storage[k] = v
  buf.num_transitions = steps
  return buf


def clocks(buf: ReplayBuffer) -> tuple[torch.Tensor, torch.Tensor]:
  """Steps since the episode began (0 on its first) and until its drop (1 on the dropping step), (rows, steps)."""
  term, trunc = buf._storage["terminated"], buf._storage["truncated"]
  age, to_drop = torch.zeros(term.shape, dtype=torch.long, device=term.device), torch.zeros(term.shape, dtype=torch.long, device=term.device)
  c = torch.full_like(age[:, 0], FAR)
  for t in reversed(range(term.shape[1])):
    c = torch.where(term[:, t], 1, torch.where(trunc[:, t], FAR, c + 1))
    to_drop[:, t] = c
  for t in range(1, term.shape[1]):
    age[:, t] = (age[:, t - 1] + 1) * ~(term | trunc)[:, t - 1]
  return age, to_drop


def ball_dist_cm(s: torch.Tensor) -> torch.Tensor:
  return 100 * (s[:, B.BALL_1_POS] - s[:, B.BALL_2_POS]).norm(dim=-1)


@torch.no_grad()
def score(dyn: Dynamics, critic: StateMLP, buf: ReplayBuffer, age: torch.Tensor, to_drop: torch.Tensor, n: int = 8192) -> dict:
  dyn.eval()
  gen = torch.Generator(buf.device).manual_seed(0)  # the same moments at every call
  s, out = buf._storage, {}

  def predict(row, start, h):  # (n, h, D), replaying the real actions
    state, states = s["state"][row, start], []
    for k in range(h):
      aux, rep = dyn(state[:, B.AUX_DIM :], s["action"][row, start + k], state[:, : B.AUX_DIM], s["sim_ctx"][row, start])
      state = torch.cat([aux, rep], -1)
      states.append(state)
    return torch.stack(states, 1)

  def moments(mask):
    row, t = mask.nonzero(as_tuple=True)
    i = torch.randperm(len(row), generator=gen, device=row.device)[:n]
    return row[i], t[i]

  groups = {"safe": (to_drop > 64) & (to_drop < FAR // 2), **{f"{k}_before": to_drop == k for k in LEADS}}
  for h in HORIZONS:
    for name, mask in groups.items():
      row, t = moments(mask & (age >= h))
      real, pred = s["state"][row, t], predict(row, t - h, h)[:, -1]
      err = (pred - real)[:, B.BALL_POS].unflatten(-1, (2, 3)).norm(dim=-1).mean(-1)
      out[f"h{h}/{name}"] = {"n": len(row), "err_mm": 1000 * err.mean().item(), "dist_real_cm": ball_dist_cm(real).mean().item(),
                             "dist_model_cm": ball_dist_cm(pred).mean().item(), "critic_real": critic(real).mean().item() / B.DT,
                             "critic_model": critic(pred).mean().item() / B.DT}
    row, t = moments((to_drop == 1) & (age >= h - 1))
    pred = predict(row, t - h + 1, h)
    out[f"h{h}/drop_seen"] = (B.baoding_term_prob(pred.flatten(0, 1), 1e-6) > 0.5).unflatten(0, pred.shape[:2]).any(1).float().mean().item()
  return out


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--train", help="leave out to only score the checkpoint")
  ap.add_argument("--test", required=True)
  ap.add_argument("--minutes", type=float, default=45)
  ap.add_argument("--eval_every", type=int, default=200, help="learner updates of 10 gradient steps")
  ap.add_argument("--device", default="cuda")
  ap.add_argument("--out", type=Path, required=True)
  args = ap.parse_args()
  torch.manual_seed(0)
  args.out.mkdir(parents=True, exist_ok=True)
  ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
  rep = B.BaodingRepresentation().to(args.device)
  dyn = Dynamics(rep, 20, 1, torch.ones(20), torch.zeros(20), (2048, 2048, 2048)).to(args.device)
  critic = StateMLP(rep.full_state_dim, (256, 128), 1, squash=False).to(args.device)
  dyn.load_state_dict(ckpt["dynamics"])
  critic.load_state_dict(ckpt["critic"])
  critic.eval()
  sets = {name: load(path, args.device) for name, path in (("test", args.test), ("train", args.train)) if path}
  times = {name: clocks(buf) for name, buf in sets.items()}
  log.info("%s", {name: tuple(buf._storage.shape) for name, buf in sets.items()})

  def report(update: int, train_s: float, losses: dict) -> None:
    row = {"update": update, "train_s": train_s, **{k: v.item() for k, v in losses.items()},
           **{name: score(dyn, critic, buf, *times[name]) for name, buf in sets.items()}}
    with open(args.out / "curve.jsonl", "a") as f:
      f.write(json.dumps(row) + "\n")
    t = row["test"]
    log.info("update %d, %.0f s: %s", update, train_s, {h: {k: round(v, 2) for k, v in (
      ("err safe", t[f"h{h}/safe"]["err_mm"]), ("err 16", t[f"h{h}/16_before"]["err_mm"]), ("critic real 16", t[f"h{h}/16_before"]["critic_real"]),
      ("critic model 16", t[f"h{h}/16_before"]["critic_model"]), ("drop seen", t[f"h{h}/drop_seen"]))} for h in HORIZONS})

  report(0, 0.0, {})
  if args.train:
    cfg = WorldModelLearnerCfg(horizon=33)
    learner = WorldModelLearner(dyn, rep, cfg, device=args.device)
    update, train_s = 0, 0.0
    while train_s < 60 * args.minutes:
      t0 = time.time()
      for _ in range(args.eval_every):
        losses = learner.update([sets["train"].sample_masked(cfg.horizon, cfg.batch_size) for _ in range(cfg.num_batches)])
      losses["Loss/state"].item()  # wait for the GPU
      update, train_s = update + args.eval_every, train_s + time.time() - t0
      report(update, train_s, losses)
      torch.save({**ckpt, "dynamics": dyn.state_dict()}, args.out / "checkpoint.pt")


if __name__ == "__main__":
  main()
