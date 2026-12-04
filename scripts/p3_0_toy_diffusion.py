"""P3.0 (LAT-39): do diffusion world-model gradients approximate the smoothed gradient?

Toy contact problem: a ball thrown horizontally at speed ``a`` from height h0 meets a
wall. If it clears the wall it flies on (x = a T); otherwise it bounces back
(x = x_w - e (a T - x_w)). The final position x jumps where the ball just clears.
Reward r(x) = -(x - x_target)^2, with the target beyond the wall.

Data regimes (what spread of outcomes the world model sees for a given action):
  A  deterministic: x = sim(a)
  B  hidden physics: wall height H ~ N(H0, sigma_H^2), not observed by the model
  C  unrecorded action noise: model conditioned on intended a, sim ran a + w

Reference: gradient of the true expected reward under the regime's noise. For A
(no noise) that is the exact gradient. Estimators compared against it:
  sim-exact  E_noise[d/da r(sim(a, noise))]  (first-order through the true sim)
  mlp        d/da r(f(a)), f an MSE-trained MLP (SuperMimic-style)
  diffusion  d/da mean_k r(G(a, z_k)), G a DDIM sampler, z_k fixed noise

  uv run python scripts/p3_0_toy_diffusion.py
"""

import argparse
import json
import logging
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

log = logging.getLogger("p3_0")
torch.set_default_dtype(torch.float32)

# Physics. Clearance threshold for H0: a* = x_w sqrt(g / (2 (h0 - H0))) = 3.13.
G_ACC, H0_BALL, T_FLIGHT, X_WALL, WALL_H, RESTITUTION = 9.81, 1.0, 0.6, 1.0, 0.5, 0.8
X_TARGET = 2.4  # reached at a = 4.0
A_LO, A_HI = 2.0, 5.0  # action range
SIGMA_H, SIGMA_A = 0.1, 0.3  # regime B and C noise


def sim(a: torch.Tensor, wall_h: torch.Tensor | float = WALL_H) -> torch.Tensor:
  """Final x after T_FLIGHT; differentiable in ``a`` except at the jump."""
  t_wall = X_WALL / a
  y_wall = H0_BALL - 0.5 * G_ACC * t_wall**2
  x_free = a * T_FLIGHT
  x_back = X_WALL - RESTITUTION * (x_free - X_WALL)
  reaches = x_free > X_WALL
  return torch.where(reaches & (y_wall <= wall_h), x_back, x_free)


def reward(x: torch.Tensor) -> torch.Tensor:
  return -((x - X_TARGET) ** 2)


def regime_noise(regime: str, n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
  """(action perturbation w, wall height H), each (n,)."""
  w = torch.zeros(n)
  h = torch.full((n,), WALL_H)
  if regime == "B":
    h = WALL_H + SIGMA_H * torch.randn(n, generator=g)
  if regime == "C":
    w = SIGMA_A * torch.randn(n, generator=g)
  return w, h


def ref_grad(regime: str, a_grid: torch.Tensor, n: int = 400_000, eps: float = 0.01) -> torch.Tensor:
  """d/da E[r(sim(a + w, H))] by central differences with common random numbers.

  Regime A is deterministic, so its "expected" reward is r(sim(a)) and the
  reference is its exact gradient (undefined only at the jump itself).
  """
  if regime == "A":
    return sim_exact_grad("A", a_grid, n=1)
  g = torch.Generator().manual_seed(1234)
  w, h = regime_noise(regime, n, g)
  out = []
  for a in a_grid:
    up = reward(sim(a + eps + w, h)).mean()
    dn = reward(sim(a - eps + w, h)).mean()
    out.append((up - dn) / (2 * eps))
  return torch.stack(out)


def sim_exact_grad(regime: str, a_grid: torch.Tensor, n: int = 20_000) -> torch.Tensor:
  g = torch.Generator().manual_seed(4321)
  w, h = regime_noise(regime, n, g)
  out = []
  for a in a_grid:
    a = a.clone().requires_grad_(True)
    reward(sim(a + w, h)).mean().backward()
    out.append(a.grad)
  return torch.stack(out)


def expected_reward(regime: str, a_grid: torch.Tensor, n: int = 100_000) -> torch.Tensor:
  g = torch.Generator().manual_seed(99)
  w, h = regime_noise(regime, n, g)
  return torch.stack([reward(sim(a + w, h)).mean() for a in a_grid])


def make_data(regime: str, n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
  """(intended action, outcome x), shapes (n, 1)."""
  g = torch.Generator().manual_seed(seed)
  a = A_LO - 0.2 + (A_HI - A_LO + 0.4) * torch.rand(n, generator=g)
  w, h = regime_noise(regime, n, g)
  return a[:, None], sim(a + w, h)[:, None]


def mlp(n_in: int, n_out: int, width: int = 128, depth: int = 3) -> nn.Sequential:
  layers, d = [], n_in
  for _ in range(depth):
    layers += [nn.Linear(d, width), nn.SiLU()]
    d = width
  return nn.Sequential(*layers, nn.Linear(d, n_out))


class Norm:
  def __init__(self, a: torch.Tensor, x: torch.Tensor):
    self.am, self.as_ = a.mean(), a.std()
    self.xm, self.xs = x.mean(), x.std()

  def a(self, a):
    return (a - self.am) / self.as_


class DeterministicWM(nn.Module):
  def __init__(self, norm: Norm):
    super().__init__()
    self.norm, self.net = norm, mlp(1, 1)

  def forward(self, a: torch.Tensor) -> torch.Tensor:  # (B, 1) -> (B, 1)
    return self.net(self.norm.a(a)) * self.norm.xs + self.norm.xm


class DiffusionWM(nn.Module):
  """DDPM (eps-prediction, linear betas) over normalized x, conditioned on a."""

  def __init__(self, norm: Norm, steps: int = 100):
    super().__init__()
    self.norm, self.steps = norm, steps
    betas = torch.linspace(1e-4, 0.02, steps)
    self.register_buffer("abar", torch.cumprod(1 - betas, 0))
    self.net = mlp(1 + 1 + 16, 1)

  def _temb(self, t: torch.Tensor) -> torch.Tensor:  # (B,) int -> (B, 16)
    f = torch.exp(torch.linspace(0, math.log(1000), 8))
    ang = t[:, None].float() / self.steps * f
    return torch.cat([ang.sin(), ang.cos()], -1)

  def eps(self, x_t, a, t):
    return self.net(torch.cat([x_t, self.norm.a(a), self._temb(t)], -1))

  def loss(self, a: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    x0 = (x - self.norm.xm) / self.norm.xs
    t = torch.randint(self.steps, (len(x),))
    ab = self.abar[t][:, None]
    noise = torch.randn_like(x0)
    x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
    return ((self.eps(x_t, a, t) - noise) ** 2).mean()

  def sample(self, a: torch.Tensor, z: torch.Tensor, n_steps: int = 20) -> torch.Tensor:
    """DDIM (eta=0): deterministic given z, so differentiable in a. a, z: (B, 1)."""
    ts = torch.linspace(self.steps - 1, 0, n_steps).round().long()
    x = z
    for i, t in enumerate(ts):
      ab = self.abar[t]
      e = self.eps(x, a, t.expand(len(x)))
      x0 = (x - (1 - ab).sqrt() * e) / ab.sqrt()
      ab_prev = self.abar[ts[i + 1]] if i + 1 < n_steps else torch.tensor(1.0)
      x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * e
    return x * self.norm.xs + self.norm.xm


def train(model: nn.Module, loss_fn, a, x, steps: int, seed: int, lr: float = 1e-3) -> float:
  torch.manual_seed(seed)
  opt = torch.optim.Adam(model.parameters(), lr=lr)
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
  for _ in range(steps):
    idx = torch.randint(len(a), (1024,))
    loss = loss_fn(a[idx], x[idx])
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
  return loss.item()


def model_grad_and_value(f, a_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """f: (B, 1) actions -> scalar mean reward per action, here called per grid point."""
  grads, vals = [], []
  for a in a_grid:
    a = a.reshape(1, 1).clone().requires_grad_(True)
    v = f(a)
    v.backward()
    grads.append(a.grad.reshape(()))
    vals.append(v.detach())
  return torch.stack(grads), torch.stack(vals)


def ascent(grad_fn, a0: float = 3.0, lr: float = 0.02, steps: int = 150) -> float:
  a = torch.tensor(a0)
  for _ in range(steps):
    a = (a + lr * grad_fn(a)).clamp(A_LO, A_HI)
  return a.item()


def run_seed(regime: str, seed: int, a_grid: torch.Tensor, args) -> dict:
  a, x = make_data(regime, args.n_data, seed)
  norm = Norm(a, x)

  det = DeterministicWM(norm)
  det_loss = train(det, lambda a, x: ((det(a) - x) ** 2).mean(), a, x, args.mlp_steps, seed)
  dif = DiffusionWM(norm)
  dif_loss = train(dif, dif.loss, a, x, args.diff_steps, seed)
  det.requires_grad_(False)
  dif.requires_grad_(False)

  z = torch.randn(args.k, 1, generator=torch.Generator().manual_seed(seed + 7))

  def f_det(a):
    return reward(det(a)).mean()

  def f_dif(a):
    return reward(dif.sample(a.expand(args.k, 1), z)).mean()

  g_det, v_det = model_grad_and_value(f_det, a_grid)
  g_dif, v_dif = model_grad_and_value(f_dif, a_grid)

  # Spread of the diffusion model's outcomes vs data, at a few actions.
  spread = {}
  for a_probe in (2.5, 3.1, 3.2, 4.0):
    xs = dif.sample(torch.full((args.k, 1), a_probe), z).squeeze(1)
    spread[a_probe] = (xs.mean().item(), xs.std().item())

  def grad_fn_det(a):
    return model_grad_and_value(f_det, a[None])[0][0]

  def grad_fn_dif(a):
    return model_grad_and_value(f_dif, a[None])[0][0]

  return {
    "losses": {"mlp": det_loss, "diffusion": dif_loss},
    "grads": {"mlp": g_det, "diffusion": g_dif},
    "values": {"mlp": v_det, "diffusion": v_dif},
    "spread": spread,
    "ascent": {"mlp": ascent(grad_fn_det), "diffusion": ascent(grad_fn_dif)},
  }


def metrics(g: torch.Tensor, ref: torch.Tensor, a_grid: torch.Tensor) -> dict:
  """Sign agreement and relative error, overall and near the jump (|a - a*| < 0.4)."""
  near = (a_grid - 3.13).abs() < 0.4
  out = {}
  for name, m in (("all", torch.ones_like(near)), ("near", near)):
    gm, rm = g[m], ref[m]
    out[f"sign_{name}"] = (torch.sign(gm) == torch.sign(rm)).float().mean().item()
    out[f"relerr_{name}"] = ((gm - rm).abs().mean() / rm.abs().mean()).item()
  return out


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--seeds", type=int, default=3)
  p.add_argument("--n-data", type=int, default=50_000)
  p.add_argument("--mlp-steps", type=int, default=4000)
  p.add_argument("--diff-steps", type=int, default=8000)
  p.add_argument("--k", type=int, default=512, help="fixed-noise samples per action")
  p.add_argument("--out", type=Path, default=Path("outputs/p3_0"))
  args = p.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  args.out.mkdir(parents=True, exist_ok=True)

  a_grid = torch.linspace(2.2, 4.8, 53)
  results: dict = {}
  for regime in ("A", "B", "C"):
    t0 = time.perf_counter()
    ref = ref_grad(regime, a_grid)
    g_sim = sim_exact_grad(regime, a_grid)
    j_true = expected_reward(regime, a_grid)

    def true_grad(a, regime=regime):
      return ref_grad(regime, a[None], n=20_000)[0]

    runs = [run_seed(regime, s, a_grid, args) for s in range(args.seeds)]
    est = {"sim-exact": [g_sim] * args.seeds,
           "mlp": [r["grads"]["mlp"] for r in runs],
           "diffusion": [r["grads"]["diffusion"] for r in runs]}
    table = {}
    for name, gs in est.items():
      ms = [metrics(g, ref, a_grid) for g in gs]
      table[name] = {k: (sum(m[k] for m in ms) / len(ms),
                         (sum((m[k] - sum(mm[k] for mm in ms) / len(ms)) ** 2 for m in ms) / len(ms)) ** 0.5)
                     for k in ms[0]}
    a_star_true = a_grid[j_true.argmax()].item()
    final_a = {name: [r["ascent"][name] for r in runs] for name in ("mlp", "diffusion")}
    final_a["sim-exact"] = [ascent(lambda a: sim_exact_grad(regime, a[None], n=2000)[0])]
    final_a["reference"] = [ascent(true_grad)]
    results[regime] = {
      "table": table, "final_a": final_a, "a_opt": a_star_true,
      "losses": [r["losses"] for r in runs], "spread": [r["spread"] for r in runs],
      "curves": {"a": a_grid.tolist(), "ref": ref.tolist(), "sim": g_sim.tolist(),
                 "true_J": j_true.tolist(),
                 "mlp_g": runs[0]["grads"]["mlp"].tolist(),
                 "dif_g": runs[0]["grads"]["diffusion"].tolist(),
                 "mlp_J": runs[0]["values"]["mlp"].tolist(),
                 "dif_J": runs[0]["values"]["diffusion"].tolist()},
    }
    log.info("regime %s done in %.0f s", regime, time.perf_counter() - t0)
    for name, row in table.items():
      log.info("  %-10s sign all %.2f±%.2f near %.2f±%.2f | relerr all %.2f±%.2f near %.2f±%.2f",
               name, *row["sign_all"], *row["sign_near"], *row["relerr_all"], *row["relerr_near"])
    log.info("  argmax true J: a=%.2f; ascent from 3.0 -> %s", a_star_true,
             {k: [round(v, 2) for v in vs] for k, vs in final_a.items()})
    log.info("  diffusion outcome (mean, std) at a: %s",
             {a: (round(m, 2), round(s, 2)) for a, (m, s) in runs[0]["spread"].items()})

  (args.out / "results.json").write_text(json.dumps(results, indent=1, default=float))
  plot(results, args.out / "p3_0_toy_diffusion.png")
  log.info("saved %s", args.out)


def plot(results: dict, path: Path) -> None:
  titles = {"A": "A: deterministic", "B": "B: hidden wall height", "C": "C: unrecorded action noise"}
  fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
  for j, (regime, r) in enumerate(results.items()):
    c = r["curves"]
    ax = axes[0, j]
    ax.plot(c["a"], c["true_J"], "k", lw=2, label="true E[r]")
    ax.plot(c["a"], c["mlp_J"], "C0", label="MLP model")
    ax.plot(c["a"], c["dif_J"], "C3", label="diffusion model")
    ax.set_title(titles[regime])
    ax.set_ylim(-6, 0.5)
    ax = axes[1, j]
    ax.axhline(0, color="0.7", lw=0.8)
    ax.plot(c["a"], c["ref"], "k", lw=2, label="reference")
    ax.plot(c["a"], c["sim"], "0.5", ls="--", label="sim exact")
    ax.plot(c["a"], c["mlp_g"], "C0", label="MLP")
    ax.plot(c["a"], c["dif_g"], "C3", label="diffusion")
    ax.set_ylim(-8, 12)
    ax.set_xlabel("action a (throw speed)")
  axes[0, 0].set_ylabel("expected reward")
  axes[1, 0].set_ylabel("dJ/da")
  axes[0, 0].legend(fontsize=8)
  axes[1, 0].legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(path, dpi=130)


if __name__ == "__main__":
  main()
