"""IC.0b (LAT-49): can proprioceptive history replace touch for predicting contacts and the balls?

Supervised, on recorded Baoding data (LAT-48). From K frames of proprioception (and touch, or
not) up to step t, plus the action at t, predict:
  touch_now    binary contacts at t       (trivial when touch is an input)
  touch_next   binary contacts at t + 1
  ball         ball positions and linear velocities at t + 1, up to swapping the two balls:
               they are identical, so nothing the hand feels tells ball 1 from ball 2

Every K uses the same windows: at least 64 in-episode frames before t, so no model can read the
time since reset from padding. Split by env: train 0-399, validation 400-447 (checkpoint
selection), test 448-511.

Datasets: "swap" (policy fed another env's touch, so actions do not leak env i's contacts) is the
main one; "own" (baoding_v1) shows the size of that leak.
"""

import argparse
import copy
import json
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.supermimic.models import build_mlp

log = logging.getLogger("ic0b")
DATASETS = {"swap": "baoding_swaptouch_v1", "own": "baoding_v1"}
POLICIES = ("blind", "trial37", "failed_s0")
ENVS = 512
SPLITS = {"train": (0, 400), "val": (400, 448), "test": (448, 512)}
K_MAX = 64
N_TOUCH, N_PROP, N_ACT = 17, 80, 20


class Data:
  def __init__(self, root: Path, dataset: str, device: str):
    parts = [torch.load(root / DATASETS[dataset] / f"{p}.pt", mmap=True)["data"] for p in POLICIES]
    get = lambda k: torch.cat([d[k] for d in parts], dim=1).to(device)  # (T, 3 * ENVS, ...)
    self.prop, self.touch, self.action = get("prop"), get("tactile"), get("action")
    self.ball = get("state")[..., B.BALL_POS.start : B.BALL_LIN_VEL.stop]  # (T, N, 12)
    done = get("terminated") | get("truncated")
    T, N = done.shape
    c = torch.cat([torch.zeros(1, N, device=device), done.float().cumsum(0)])  # c[t] = dones before t
    # Valid t: frames t-K_MAX+1 .. t+1 belong to one episode, i.e. no done in [t-K_MAX+1, t].
    t = torch.arange(K_MAX - 1, T - 1, device=device)
    ok = c[t + 1] == c[t - K_MAX + 1]
    env = torch.arange(N, device=device) % ENVS
    self.index = {}  # split -> (M, 2) of (t, env column)
    for s, (a, b) in SPLITS.items():
      i = (ok & (env >= a) & (env < b)).nonzero()
      self.index[s] = torch.stack([t[i[:, 0]], i[:, 1]], dim=1)
    tr = env < SPLITS["train"][1]
    stats = lambda x: (x[:, tr].mean((0, 1)), x[:, tr].std((0, 1)) + 1e-6)
    self.prop_ms, self.act_ms = stats(self.prop), stats(self.action)
    # One mean / std per axis shared by both balls, so that swapping them is well defined.
    mean, std = (x.reshape(2, 2, 3).mean(1, keepdim=True).expand(2, 2, 3).reshape(12) for x in stats(self.ball))
    self.ball_ms = (mean, std)

  def batch(self, idx: torch.Tensor, K: int, use_touch: bool):
    """(B, 2) -> sequence (B, K, F), action (B, 20), targets."""
    t, n = idx[:, 0], idx[:, 1]
    ts = t[:, None] + torch.arange(-K + 1, 1, device=t.device)
    x = (self.prop[ts, n[:, None]] - self.prop_ms[0]) / self.prop_ms[1]
    if use_touch:
      x = torch.cat([x, 2 * self.touch[ts, n[:, None]] - 1], dim=-1)
    a = (self.action[t, n] - self.act_ms[0]) / self.act_ms[1]
    ball = (self.ball[t + 1, n] - self.ball_ms[0]) / self.ball_ms[1]
    return x, a, (self.touch[t, n], self.touch[t + 1, n], ball)


class Net(nn.Module):
  """MLP on stacked frames (as RoTO's obs_stack), or a GRU whose size does not depend on K."""

  def __init__(self, arch: str, K: int, use_touch: bool, hidden: int = 512):
    super().__init__()
    f, out = N_PROP + N_TOUCH * use_touch, 2 * N_TOUCH + 12
    self.gru = nn.GRU(f, hidden, batch_first=True) if arch == "gru" else None
    self.mlp = build_mlp((hidden if arch == "gru" else K * f) + N_ACT, (hidden,) * 3, out)

  def forward(self, x, a):
    h = self.gru(x)[0][:, -1] if self.gru is not None else x.flatten(1)
    return self.mlp(torch.cat([h, a], dim=-1)).split([N_TOUCH, N_TOUCH, 12], dim=-1)


def swap_balls(x: torch.Tensor) -> torch.Tensor:
  """(..., 12) [pos1, pos2, vel1, vel2] -> the same with the balls exchanged."""
  return x.unflatten(-1, (2, 2, 3)).flip(-2).flatten(-3)


def match(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
  """``true`` with the balls in the order that fits ``pred`` best (normalised units)."""
  a, b = ((pred - t).square().mean(-1, keepdim=True) for t in (true, swap_balls(true)))
  return torch.where(a <= b, true, swap_balls(true))


def loss_fn(out, target) -> torch.Tensor:
  bce = F.binary_cross_entropy_with_logits
  return bce(out[0], target[0]) + bce(out[1], target[1]) + F.mse_loss(out[2], match(out[2], target[2]))


def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
  """Mean AUROC over sensors active in 1-99% of samples. score, label: (M, 17)."""
  rate = label.mean(0)
  keep = (rate > 0.01) & (rate < 0.99)
  if not keep.any():
    return float("nan")
  s, y = score[:, keep].double(), label[:, keep].double()
  rank = torch.empty_like(s)
  for j in range(s.shape[1]):  # average ranks over ties (binary persistence scores)
    _, inv, cnt = s[:, j].unique(return_inverse=True, return_counts=True)
    end = cnt.cumsum(0).double()
    rank[:, j] = (end - (cnt - 1) / 2)[inv]
  pos, m = y.sum(0), y.shape[0]
  return (((rank * y).sum(0) - pos * (pos + 1) / 2) / (pos * (m - pos))).mean().item()


def metrics(data: Data, idx: torch.Tensor, now, nxt, ball) -> dict:
  """Scores per policy. now / nxt: contact scores (M, 17); ball: normalised prediction (M, 12)."""
  t, n = idx[:, 0], idx[:, 1]
  y0, y1 = data.touch[t, n], data.touch[t + 1, n]
  true = match(ball, (data.ball[t + 1, n] - data.ball_ms[0]) / data.ball_ms[1]) * data.ball_ms[1] + data.ball_ms[0]
  pred = ball * data.ball_ms[1] + data.ball_ms[0]
  out = {}
  for i, p in enumerate(POLICIES):
    m = n // ENVS == i
    pos = 1000 * (pred - true)[m, :6].unflatten(-1, (2, 3)).norm(dim=-1)
    vel = (pred - true)[m, 6:].unflatten(-1, (2, 3)).norm(dim=-1)
    flip = y0[m] != y1[m]
    out[p] = {"touch_now_auroc": auroc(now[m], y0[m]), "touch_next_auroc": auroc(nxt[m], y1[m]),
              "touch_next_nll": F.binary_cross_entropy_with_logits(nxt[m], y1[m]).item(),
              "touch_next_acc": ((nxt[m] > 0) == y1[m].bool()).float().mean().item(),
              "flip_frac": flip.float().mean().item(),
              "touch_next_acc_on_flips": ((nxt[m] > 0) == y1[m].bool())[flip].float().mean().item(),
              "ball_pos_mm": pos.mean().item(), "ball_vel_mps": vel.mean().item(), "n": int(m.sum())}
  return out


@torch.no_grad()
def predict(net: Net, data: Data, idx: torch.Tensor, K: int, use_touch: bool):
  outs = [net(*data.batch(b, K, use_touch)[:2]) for b in idx.split(8192)]
  return [torch.cat(o) for o in zip(*outs)]


def run(data: Data, arch: str, K: int, use_touch: bool, seed: int, steps: int) -> dict:
  torch.manual_seed(seed)
  device = data.prop.device
  net = Net(arch, K, use_touch).to(device)
  opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
  train, val, test = data.index["train"], data.index["val"], data.index["test"]
  val = val[torch.randperm(len(val), generator=torch.Generator().manual_seed(0)).to(device)[:32768]]
  best, best_state, best_step, t0 = float("inf"), None, 0, time.time()
  for i in range(1, steps + 1):
    b = train[torch.randint(len(train), (4096,), device=device)]
    x, a, y = data.batch(b, K, use_touch)
    loss = loss_fn(net(x, a), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    sched.step()
    if i % max(steps // 20, 1) == 0:
      _, _, y = data.batch(val, 1, False)
      v = loss_fn(predict(net, data, val, K, use_touch), y).item()
      if v < best:
        best, best_state, best_step = v, copy.deepcopy(net.state_dict()), i
  net.load_state_dict(best_state)
  return {"arch": arch, "K": K, "touch": use_touch, "seed": seed, "train_loss": loss.item(), "val_loss": best,
          "best_step": best_step, "s": time.time() - t0,
          "test": metrics(data, test, *predict(net, data, test, K, use_touch))}


def reference(data: Data) -> dict:
  """No-change baseline (reads the true touch and balls at t) and the per-policy training mean."""
  idx = data.index["test"]
  t, n = idx[:, 0], idx[:, 1]
  now = 2 * data.touch[t, n] - 1
  ball = (data.ball[t, n] - data.ball_ms[0]) / data.ball_ms[1]
  tr = data.index["train"]
  mean_touch, mean_ball = torch.empty_like(now), torch.empty_like(ball)
  for i in range(len(POLICIES)):
    b = tr[tr[:, 1] // ENVS == i]
    mean_touch[n // ENVS == i] = data.touch[b[:, 0], b[:, 1]].mean(0) - 0.5
    mean_ball[n // ENVS == i] = ((data.ball[b[:, 0], b[:, 1]] - data.ball_ms[0]) / data.ball_ms[1]).mean(0)
  return {"no_change": metrics(data, idx, now, now, ball),
          "policy_mean": metrics(data, idx, mean_touch, mean_touch, mean_ball)}


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
  ap = argparse.ArgumentParser()
  ap.add_argument("--data", type=Path, required=True)
  ap.add_argument("--dataset", choices=DATASETS, required=True)
  ap.add_argument("--arch", choices=("mlp", "gru"), required=True)
  ap.add_argument("--seed", type=int, required=True)
  ap.add_argument("--steps", type=int, default=10000)
  ap.add_argument("--out", type=Path, required=True)
  args = ap.parse_args()
  data = Data(args.data, args.dataset, "cuda" if torch.cuda.is_available() else "cpu")
  log.info("windows %s", {k: len(v) for k, v in data.index.items()})
  res = {"dataset": args.dataset, "windows": {k: len(v) for k, v in data.index.items()},
         "reference": reference(data), "runs": []}
  for K in (1, 4, 16, 64):
    for use_touch in (False, True):
      res["runs"].append(run(data, args.arch, K, use_touch, args.seed, args.steps))
      log.info("%s", json.dumps(res["runs"][-1]))
  args.out.parent.mkdir(parents=True, exist_ok=True)
  args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
  main()
