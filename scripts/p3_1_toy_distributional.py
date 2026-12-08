"""P3.1 (LAT-40): when does a model of the outcome distribution beat a model of the mean?

Three follow-ups to P3.0 (``scripts/p3_0_toy_diffusion.py``), data regimes B and C only:

  1 nonlinear  one-step ball-over-wall, narrow target band r = exp(-(x - x_t)^2 / 2 s^2)
  2 event      one-step, r = 1[x > X_WALL] ("cleared the wall") and the smooth surrogate
               r_tau = sigmoid((x - X_WALL) / tau); reference = d/da P(clear)
  3 multistep  ball bouncing on a floor, one-step models rolled out for H in {1, 4, 16}

Estimators (as in P3.0): reference (CRN central differences on the true sim under the
regime noise), sim-exact (pathwise autograd through the true sim, averaged over the same
noise), MLP (MSE, deterministic), diffusion (DDPM, pathwise through DDIM with fixed noise).

  uv run python scripts/p3_1_toy_distributional.py [--smoke]
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3_0_toy_diffusion as p30  # noqa: E402
from p3_0_toy_diffusion import X_WALL, DeterministicWM, DiffusionWM, Norm, make_data, mlp, regime_noise, sim, train  # noqa: E402

log = logging.getLogger("p3_1")
torch.set_default_dtype(torch.float32)

REGIMES = ("B", "C")
BANDS = {"band x*=2.0": (2.0, 0.2), "band x*=2.4": (2.4, 0.2)}  # (x_target, s)
TAUS = (0.1, 0.3)


def band(x: torch.Tensor, xt: float, s: float) -> torch.Tensor:
  return torch.exp(-((x - xt) ** 2) / (2 * s * s))


def clear(x: torch.Tensor) -> torch.Tensor:
  return (x > X_WALL).float()


def surrogate(x: torch.Tensor, tau: float) -> torch.Tensor:
  return torch.sigmoid((x - X_WALL) / tau)


# ---------------------------------------------------------------- one-step (exp 1, 2)
def ref_grad(rfun, regime: str, a_grid: torch.Tensor, n: int, eps: float = 0.01, seed: int = 1234) -> torch.Tensor:
  """d/da E[rfun(sim(a + w, H))] by central differences with common random numbers."""
  w, h = regime_noise(regime, n, torch.Generator().manual_seed(seed))
  return torch.stack([(rfun(sim(a + eps + w, h)).mean() - rfun(sim(a - eps + w, h)).mean()) / (2 * eps)
                      for a in a_grid])


def sim_exact_grad(rfun, regime: str, a_grid: torch.Tensor, n: int = 20_000) -> torch.Tensor:
  w, h = regime_noise(regime, n, torch.Generator().manual_seed(4321))
  out = []
  for a in a_grid:
    a = a.clone().requires_grad_(True)
    out.append(torch.autograd.grad(rfun(sim(a + w, h)).mean(), a)[0])
  return torch.stack(out)


def expected(rfun, regime: str, a_grid: torch.Tensor, n: int) -> torch.Tensor:
  w, h = regime_noise(regime, n, torch.Generator().manual_seed(99))
  return torch.stack([rfun(sim(a + w, h)).mean() for a in a_grid])


def corr(g: torch.Tensor, ref: torch.Tensor) -> float:
  g, ref = g - g.mean(), ref - ref.mean()
  return (g * ref).sum().item() / max((g.norm() * ref.norm()).item(), 1e-12)


def metrics_band(g, ref, a_grid) -> dict:
  out = p30.metrics(g, ref, a_grid)  # sign/relerr, all and near the jump
  out["corr"] = corr(g, ref)
  return out


def metrics_event(g, ref) -> dict:
  """The reference dP(clear)/da is ~0 far from the jump, so sign is scored only where
  |ref| > 5% of its max. The surrogate changes the objective, so correlation matters most."""
  sup = ref.abs() > 0.05 * ref.abs().max()
  return {"sign_support": (torch.sign(g[sup]) == torch.sign(ref[sup])).float().mean().item(),
          "relerr_all": ((g - ref).abs().mean() / ref.abs().mean()).item(),
          "corr": corr(g, ref)}


def agg(ms: list[dict]) -> dict:
  """mean, std (population, as in P3.0) over seeds for each metric."""
  out = {}
  for k in ms[0]:
    v = torch.tensor([m[k] for m in ms], dtype=torch.float64)
    out[k] = (v.mean().item(), v.std(unbiased=False).item())
  return out


def run_one_step_seed(regime: str, seed: int, a_grid: torch.Tensor, args) -> dict:
  """Same data, models and training as P3.0's run_seed (so P3.0's numbers carry over)."""
  a, x = make_data(regime, args.n_data, seed)
  norm = Norm(a, x)
  det = DeterministicWM(norm)
  det_loss = train(det, lambda a, x: ((det(a) - x) ** 2).mean(), a, x, args.mlp_steps, seed)
  dif = DiffusionWM(norm)
  dif_loss = train(dif, dif.loss, a, x, args.diff_steps, seed)
  det.requires_grad_(False)
  dif.requires_grad_(False)
  z = torch.randn(args.k, 1, generator=torch.Generator().manual_seed(seed + 7))
  models = {"mlp": lambda a: det(a), "diffusion": lambda a: dif.sample(a.expand(args.k, 1), z)}
  out = {"losses": {"mlp": det_loss, "diffusion": dif_loss}, "band": {}, "event": {}}

  for name, (xt, s) in BANDS.items():
    res = {"grads": {}, "values": {}, "ascent": {}}
    for m, f in models.items():
      fr = lambda a, f=f: band(f(a), xt, s).mean()  # noqa: E731
      g, v = p30.model_grad_and_value(fr, a_grid)
      res["grads"][m], res["values"][m] = g, v
      res["ascent"][m] = p30.ascent(lambda a, fr=fr: p30.model_grad_and_value(fr, a[None])[0][0],
                                    lr=args.asc_lr, steps=args.asc_steps)
    out["band"][name] = res

  # Event reward. The indicator is piecewise constant in x, so autograd has no path to a.
  # Check it numerically: per-sample finite difference (eps 1e-4) with the same fixed noise.
  ev = {"values": {}, "grads": {}, "pathwise_nonzero": {}}
  for m, f in models.items():
    ev["values"][m] = torch.stack([clear(f(a.reshape(1, 1))).mean() for a in a_grid])
    up = torch.stack([clear(f(a.reshape(1, 1) + 1e-4)) for a in a_grid])
    dn = torch.stack([clear(f(a.reshape(1, 1) - 1e-4)) for a in a_grid])
    ev["pathwise_nonzero"][m] = ((up != dn).float().mean().item(), up.numel())
    for tau in TAUS:
      ev["grads"][(m, tau)] = p30.model_grad_and_value(lambda a, f=f, tau=tau: surrogate(f(a), tau).mean(), a_grid)[0]
  out["event"] = ev
  return out


def one_step(args) -> dict:
  a_grid = torch.linspace(2.2, 4.8, args.grid)
  results = {}
  for regime in REGIMES:
    t0 = time.perf_counter()
    runs = [run_one_step_seed(regime, s, a_grid, args) for s in range(args.seeds)]
    res = {"losses": [r["losses"] for r in runs], "band": {}, "event": {}}
    log.info("[1-step %s] final train loss (normalized): %s", regime,
             [{k: round(v, 4) for k, v in r["losses"].items()} for r in runs])

    for name, (xt, s) in BANDS.items():
      rfun = lambda x, xt=xt, s=s: band(x, xt, s)  # noqa: E731
      ref = ref_grad(rfun, regime, a_grid, args.ref_n)
      g_sim = sim_exact_grad(rfun, regime, a_grid)
      j_true = expected(rfun, regime, a_grid, args.ref_n // 4)
      est = {"sim-exact": [g_sim] * args.seeds, **{m: [r["band"][name]["grads"][m] for r in runs] for m in ("mlp", "diffusion")}}
      table = {e: agg([metrics_band(g, ref, a_grid) for g in gs]) for e, gs in est.items()}
      final_a = {m: [r["band"][name]["ascent"][m] for r in runs] for m in ("mlp", "diffusion")}
      final_a["sim-exact"] = [p30.ascent(lambda a: sim_exact_grad(rfun, regime, a[None], n=2000)[0],
                                         lr=args.asc_lr, steps=args.asc_steps)]
      final_a["reference"] = [p30.ascent(lambda a: ref_grad(rfun, regime, a[None], n=20_000)[0],
                                         lr=args.asc_lr, steps=args.asc_steps)]
      res["band"][name] = {
        "table": table, "final_a": final_a, "a_opt": a_grid[j_true.argmax()].item(),
        "curves": {"a": a_grid.tolist(), "ref": ref.tolist(), "sim": g_sim.tolist(), "true_J": j_true.tolist(),
                   **{f"{m}_g": runs[0]["band"][name]["grads"][m].tolist() for m in ("mlp", "diffusion")},
                   **{f"{m}_J": runs[0]["band"][name]["values"][m].tolist() for m in ("mlp", "diffusion")}}}
      log.info("[1-step %s] %s: argmax true J a=%.2f; ascent from 3.0 -> %s", regime, name,
               res["band"][name]["a_opt"], {k: [round(v, 2) for v in vs] for k, vs in final_a.items()})
      for e, row in table.items():
        log.info("    %-10s sign near %.2f±%.2f all %.2f±%.2f | relerr all %.2f±%.2f | corr %.2f±%.2f",
                 e, *row["sign_near"], *row["sign_all"], *row["relerr_all"], *row["corr"])

    ref_ev = ref_grad(clear, regime, a_grid, args.ref_n)
    p_true = expected(clear, regime, a_grid, args.ref_n // 4)
    nz = {m: [r["event"]["pathwise_nonzero"][m][0] for r in runs] for m in ("mlp", "diffusion")}
    log.info("[1-step %s] event: per-sample pathwise d1[x>X]/da nonzero fraction %s (of %s grid x sample pairs)",
             regime, nz, {m: runs[0]["event"]["pathwise_nonzero"][m][1] for m in ("mlp", "diffusion")})
    ev = {"pathwise_nonzero_frac": nz, "table": {}, "curves": {"a": a_grid.tolist(), "ref": ref_ev.tolist(),
          "p_true": p_true.tolist(), **{f"{m}_P": runs[0]["event"]["values"][m].tolist() for m in ("mlp", "diffusion")}}}
    for tau in TAUS:
      rfun = lambda x, tau=tau: surrogate(x, tau)  # noqa: E731
      g_sim = sim_exact_grad(rfun, regime, a_grid)
      est = {"sim-exact": [g_sim] * args.seeds, **{m: [r["event"]["grads"][(m, tau)] for r in runs] for m in ("mlp", "diffusion")}}
      ev["table"][tau] = {e: agg([metrics_event(g, ref_ev) for g in gs]) for e, gs in est.items()}
      ev["curves"][f"tau{tau}"] = {"sim": g_sim.tolist(),
                                   **{m: runs[0]["event"]["grads"][(m, tau)].tolist() for m in ("mlp", "diffusion")}}
      for e, row in ev["table"][tau].items():
        log.info("    tau %.1f %-10s sign %.2f±%.2f | relerr %.2f±%.2f | corr %.2f±%.2f",
                 tau, e, *row["sign_support"], *row["relerr_all"], *row["corr"])
    res["event"] = ev
    results[regime] = res
    log.info("[1-step %s] done in %.0f s", regime, time.perf_counter() - t0)
  return results


# ---------------------------------------------------------------- multi-step (exp 3)
# Ball on a floor. Each step a push u is added to the velocity (semi-implicit Euler);
# below the floor the ball is reflected with restitution E_REST. Policy: u_t = theta.
# The step map is continuous in y but jumps in v (v -> -e v) where the contact step
# changes, so the H-step return jumps in theta for H >= 2.
DT, G_ACC, E_REST = 0.05, 9.81, 0.8
Y0, V0 = 0.3, -2.0  # thrown down: first contact at step 3 (theta < 0.49) or 4
Y_TARGET, S_Y = 0.3, 0.1  # narrow height band, reward summed over steps
SIGMA_FLOOR, SIGMA_U = 0.05, 0.1  # regime B (per episode), regime C (per step)
TH_LO, TH_HI = 0.0, 0.6
HS = (1, 4, 16)


def ball_step(y, v, u, floor):
  v = v + u - G_ACC * DT
  y = y + DT * v
  hit = y < floor
  return torch.where(hit, floor + E_REST * (floor - y), y), torch.where(hit, -E_REST * v, v)


def ball_noise(regime: str, n: int, g: torch.Generator, steps: int = max(HS)):
  """(floor height (n,), action noise (steps, n))."""
  floor, w = torch.zeros(n), torch.zeros(steps, n)
  if regime == "B":
    floor = SIGMA_FLOOR * torch.randn(n, generator=g)
  if regime == "C":
    w = SIGMA_U * torch.randn(steps, n, generator=g)
  return floor, w


def true_returns(theta, floor, w) -> torch.Tensor:
  """Prefix returns for each H in HS, shape (len(HS), n). theta: scalar or (n,)."""
  n = len(floor)
  y, v, ret, out = torch.full((n,), Y0), torch.full((n,), V0), torch.zeros(n), []
  for t in range(max(HS)):
    y, v = ball_step(y, v, theta + w[t], floor)
    ret = ret + band(y, Y_TARGET, S_Y)
    if t + 1 in HS:
      out.append(ret)
  return torch.stack(out)


def ms_ref(regime: str, th_grid, n: int, seed: int, eps: float = 0.01):
  """CRN central differences of E[J_H]; returns (grads, values), each (len(HS), n_theta)."""
  floor, w = ball_noise(regime, n, torch.Generator().manual_seed(seed))
  g = [(true_returns(t + eps, floor, w).mean(1) - true_returns(t - eps, floor, w).mean(1)) / (2 * eps) for t in th_grid]
  j = [true_returns(t, floor, w).mean(1) for t in th_grid]
  return torch.stack(g, 1), torch.stack(j, 1)


def per_sample_grads(theta_full, rets: torch.Tensor, shape) -> torch.Tensor:
  """rets (len(HS), N) built from theta_full (N,) -> per-sample dJ_H/dtheta, (len(HS), *shape)."""
  return torch.stack([torch.autograd.grad(rets[i].sum(), theta_full, retain_graph=True)[0].reshape(shape)
                      for i in range(len(HS))])


def ms_sim_exact(regime: str, th_grid, n: int):
  floor, w = ball_noise(regime, n, torch.Generator().manual_seed(4321))
  out = []
  for t in th_grid:
    th = t.repeat(n).requires_grad_(True)
    out.append(per_sample_grads(th, true_returns(th, floor, w), (n,)))
  return torch.stack(out, 1)  # (len(HS), n_theta, n)


def ms_data(regime: str, n: int, seed: int):
  """Random one-step transitions. cond (n, 3) = (y, v, u_intended), target (n, 2) = delta state.
  Half the gaps above the floor are drawn near it, so contact is not a rare event."""
  g = torch.Generator().manual_seed(seed)
  floor, w = ball_noise(regime, n, g, steps=1)
  near = torch.rand(n, generator=g) < 0.5
  gap = torch.where(near, 0.3, 1.6) * torch.rand(n, generator=g)
  y = floor + gap
  v = -4.5 + 9.0 * torch.rand(n, generator=g)
  u = TH_LO - 3 * SIGMA_U + (TH_HI - TH_LO + 6 * SIGMA_U) * torch.rand(n, generator=g)
  y2, v2 = ball_step(y, v, u + w[0], floor)
  return torch.stack([y, v, u], 1), torch.stack([y2 - y, v2 - v], 1)


class VecNorm(Norm):
  """Per-dimension version of P3.0's Norm (same attribute names, so P3.0's models work)."""

  def __init__(self, c: torch.Tensor, x: torch.Tensor):
    self.am, self.as_ = c.mean(0), c.std(0)
    self.xm, self.xs = x.mean(0), x.std(0)


def ms_models(c, d, seed: int, args):
  norm = VecNorm(c, d)
  det, dif = DeterministicWM(norm), DiffusionWM(norm)
  torch.manual_seed(seed)  # P3.0's nets are 1-D; replace them with 3-in / 2-out ones
  det.net, dif.net = mlp(3, 2), mlp(2 + 3 + 16, 2)
  det_loss = train(det, lambda c, d: ((det(c) - d) ** 2 / norm.xs**2).mean(), c, d, args.ms_mlp_steps, seed)
  dif_loss = train(dif, dif.loss, c, d, args.ms_diff_steps, seed)
  det.requires_grad_(False)
  dif.requires_grad_(False)
  return det, dif, {"mlp": det_loss, "diffusion": dif_loss}


def model_rollout(step_fn, th_grid, k: int, chunk: int):
  """Rollouts of a learned one-step model; theta is copied per sample so one backward gives
  per-sample gradients. Thetas are processed in chunks to bound memory.
  step_fn(t, cond (N, 3)) -> delta state (N, 2). Returns (per-sample grads, values),
  each (len(HS), n_theta, k)."""
  gs, js = [], []
  for th_c in th_grid.split(chunk):
    th = th_c.repeat_interleave(k).requires_grad_(True)
    n = len(th)
    y, v, ret, rets = torch.full((n,), Y0), torch.full((n,), V0), torch.zeros(n), []
    for t in range(max(HS)):
      dlt = step_fn(t, torch.stack([y, v, th], 1))
      y, v = y + dlt[:, 0], v + dlt[:, 1]
      ret = ret + band(y, Y_TARGET, S_Y)
      if t + 1 in HS:
        rets.append(ret)
    rets = torch.stack(rets)
    shape = (len(th_c), k)
    gs.append(per_sample_grads(th, rets, shape))
    js.append(rets.detach().reshape(len(HS), *shape))
  return torch.cat(gs, 1), torch.cat(js, 1)


def metrics_ms(g, ref) -> dict:
  return {"sign": (torch.sign(g) == torch.sign(ref)).float().mean().item(),
          "relerr": ((g - ref).abs().mean() / ref.abs().mean()).item(), "corr": corr(g, ref)}


def multi_step(args) -> dict:
  th_grid = torch.linspace(TH_LO, TH_HI, args.th_grid)
  results = {}
  for regime in REGIMES:
    t0 = time.perf_counter()
    ref, j_true = ms_ref(regime, th_grid, args.ms_ref_n, seed=1234)
    ref2, _ = ms_ref(regime, th_grid, args.ms_ref_n, seed=5678)
    g_sim_ps = ms_sim_exact(regime, th_grid, args.ms_sim_n)
    runs = []
    for seed in range(args.seeds):
      c, d = ms_data(regime, args.ms_n_data, seed)
      det, dif, losses = ms_models(c, d, seed, args)
      z = torch.randn(max(HS), args.ms_k, 2, generator=torch.Generator().manual_seed(seed + 7))
      g_mlp, j_mlp = model_rollout(lambda t, c: det(c), th_grid, 1, len(th_grid))
      # same fixed noise z[t, k] for every theta (common random numbers)
      g_dif, j_dif = model_rollout(lambda t, c: dif.sample(c, z[t].repeat(len(c) // args.ms_k, 1)),
                                   th_grid, args.ms_k, args.ms_chunk)
      runs.append({"losses": losses, "mlp": (g_mlp, j_mlp), "diffusion": (g_dif, j_dif)})
    log.info("[multi %s] final train loss (normalized): %s", regime,
             [{k: round(v, 4) for k, v in r["losses"].items()} for r in runs])

    table, ref_noise, scale = {}, {}, {}
    for i, H in enumerate(HS):
      sc = ref[i].abs().mean().item()
      scale[H] = sc
      ref_noise[H] = metrics_ms(ref2[i], ref[i])
      est = {"sim-exact": [g_sim_ps[i].mean(1)] * args.seeds,
             **{m: [r[m][0][i].mean(1) for r in runs] for m in ("mlp", "diffusion")}}
      table[H] = {e: agg([metrics_ms(g, ref[i]) for g in gs]) for e, gs in est.items()}
      for m in ("mlp", "diffusion"):
        gs = torch.stack([r[m][0][i].mean(1) for r in runs])  # (seeds, n_theta)
        table[H][m]["seed_std"] = ((gs.std(0, unbiased=False).mean() / sc).item(), 0.0)
        js = torch.stack([r[m][1][i].mean(1) for r in runs])
        table[H][m]["value_relerr"] = agg([{"v": ((j - j_true[i]).abs().mean() / j_true[i].abs().mean()).item()} for j in js])["v"]
      table[H]["diffusion"]["sample_std"] = agg([{"v": (r["diffusion"][0][i].std(1).mean() / sc).item()} for r in runs])["v"]
      table[H]["sim-exact"]["sample_std"] = ((g_sim_ps[i].std(1).mean() / sc).item(), 0.0)
      log.info("[multi %s] H=%d  mean|ref|=%.3f  ref self-check (2nd noise seed): sign %.2f relerr %.2f corr %.2f",
               regime, H, sc, ref_noise[H]["sign"], ref_noise[H]["relerr"], ref_noise[H]["corr"])
      for e, row in table[H].items():
        log.info("    %-10s %s", e, " | ".join(f"{k} {m:.2f}±{s:.2f}" for k, (m, s) in row.items()))

    results[regime] = {
      "losses": [r["losses"] for r in runs], "table": table, "ref_noise": ref_noise, "ref_scale": scale,
      "curves": {"theta": th_grid.tolist(), "ref": ref.tolist(), "true_J": j_true.tolist(),
                 "sim": g_sim_ps.mean(2).tolist(),
                 **{f"{m}_g": [r[m][0].mean(2).tolist() for r in runs] for m in ("mlp", "diffusion")},
                 **{f"{m}_J": runs[0][m][1].mean(2).tolist() for m in ("mlp", "diffusion")}}}
    log.info("[multi %s] done in %.0f s", regime, time.perf_counter() - t0)
  return results


def sanity_checks() -> None:
  """Print the discontinuities the experiments rely on."""
  a = torch.tensor([3.0, 3.1, 3.12, 3.14, 3.2, 3.5])
  log.info("sanity 1-step: sim(a) at a=%s -> %s", a.tolist(), [round(v, 2) for v in sim(a).tolist()])
  for t in (0.0, 0.1, 0.12, 0.45, 0.48, 0.5, 0.6):
    y, v, hits = Y0, V0, []
    for k in range(max(HS)):
      v = v + t - G_ACC * DT
      y = y + DT * v
      if y < 0:
        y, v = -E_REST * y, -E_REST * v
        hits.append(k + 1)
    j = true_returns(torch.tensor(t), torch.zeros(1), torch.zeros(max(HS), 1))[:, 0]
    log.info("sanity multi: theta=%.2f contact steps %s, J_H (H=%s) = %s", t, hits, HS, [round(x, 3) for x in j.tolist()])


def plot(one: dict, ms: dict, out: Path) -> list[Path]:
  """Plots from the JSON form of the results (string keys)."""
  paths = []
  fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True)
  for i, regime in enumerate(REGIMES):
    for j, name in enumerate(BANDS):
      c = one[regime]["band"][name]["curves"]
      ax = axes[i, j]
      ax.axhline(0, color="0.7", lw=0.8)
      ax.plot(c["a"], c["ref"], "k", lw=2, label="reference")
      ax.plot(c["a"], c["sim"], "0.5", ls="--", label="sim exact")
      ax.plot(c["a"], c["mlp_g"], "C0", label="MLP")
      ax.plot(c["a"], c["diffusion_g"], "C3", label="diffusion")
      ax.set_title(f"{regime}: {name}, s=0.2 (dJ/da)")
    c = one[regime]["event"]["curves"]
    ax = axes[i, 2]
    ax.plot(c["a"], c["p_true"], "k", lw=2, label="true P(clear)")
    ax.plot(c["a"], c["mlp_P"], "C0", label="MLP: 1[f(a)>X]")
    ax.plot(c["a"], c["diffusion_P"], "C3", label="diffusion: mean_k 1[G>X]")
    ax.set_title(f"{regime}: event value")
    ax = axes[i, 3]
    ax.axhline(0, color="0.7", lw=0.8)
    ax.plot(c["a"], c["ref"], "k", lw=2, label="reference dP/da")
    for tau, ls in zip(TAUS, ("-", ":")):
      ax.plot(c["a"], c[f"tau{tau}"]["mlp"], "C0", ls=ls, label=f"MLP tau={tau}")
      ax.plot(c["a"], c[f"tau{tau}"]["diffusion"], "C3", ls=ls, label=f"diffusion tau={tau}")
    ax.set_title(f"{regime}: event gradient (surrogate)")
  for ax in axes[1]:
    ax.set_xlabel("action a (throw speed)")
  axes[0, 0].legend(fontsize=7)
  axes[0, 2].legend(fontsize=7)
  axes[0, 3].legend(fontsize=7)
  fig.tight_layout()
  paths.append(out / "p3_1_one_step.png")
  fig.savefig(paths[-1], dpi=120)
  plt.close(fig)

  fig, axes = plt.subplots(2, 4, figsize=(17, 7))
  for i, regime in enumerate(REGIMES):
    c = ms[regime]["curves"]
    for j, H in enumerate(HS):
      ax = axes[i, j]
      ax.axhline(0, color="0.7", lw=0.8)
      ax.plot(c["theta"], c["ref"][j], "k", lw=2, label="reference")
      ax.plot(c["theta"], c["sim"][j], "0.5", ls="--", label="sim exact")
      ax.plot(c["theta"], c["mlp_g"][0][j], "C0", label="MLP")
      ax.plot(c["theta"], c["diffusion_g"][0][j], "C3", label="diffusion")
      lim = 3 * max(abs(x) for x in c["ref"][j])  # model spikes beyond this are clipped
      ax.set_ylim(-lim, lim)
      ax.set_title(f"{regime}: dJ_H/dtheta, H={H} (seed 0)")
      ax.set_xlabel("theta (push per step)")
    ax = axes[i, 3]
    t = ms[regime]["table"]
    for m, col in (("mlp", "C0"), ("diffusion", "C3"), ("sim-exact", "0.5")):
      mu = [t[str(H)][m]["relerr"][0] for H in HS]
      sd = [t[str(H)][m]["relerr"][1] for H in HS]
      ax.errorbar(HS, mu, yerr=sd, color=col, marker="o", capsize=3, label=m)
    ax.set_xscale("log", base=2)
    ax.set_xticks(HS, [str(h) for h in HS])
    ax.set_xlabel("horizon H")
    ax.set_title(f"{regime}: relative error vs H")
  axes[0, 0].legend(fontsize=7)
  axes[0, 3].legend(fontsize=7)
  fig.tight_layout()
  paths.append(out / "p3_1_multi_step.png")
  fig.savefig(paths[-1], dpi=120)
  plt.close(fig)
  return paths


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--smoke", action="store_true", help="tiny sizes, < 1 min")
  p.add_argument("--out", type=Path, default=Path("outputs/p3_1"))
  p.add_argument("--replot", action="store_true", help="only redraw figures from results.json")
  args = p.parse_args()
  full = dict(seeds=3, n_data=50_000, mlp_steps=4000, diff_steps=8000, k=512, grid=53, ref_n=400_000,
              asc_lr=0.05, asc_steps=150, ms_n_data=100_000, ms_mlp_steps=8000, ms_diff_steps=16_000,
              ms_k=256, ms_chunk=4, th_grid=31, ms_ref_n=200_000, ms_sim_n=20_000)
  smoke = dict(seeds=1, n_data=4000, mlp_steps=200, diff_steps=300, k=32, grid=11, ref_n=20_000,
               asc_lr=0.05, asc_steps=10, ms_n_data=4000, ms_mlp_steps=200, ms_diff_steps=300,
               ms_k=16, ms_chunk=4, th_grid=7, ms_ref_n=20_000, ms_sim_n=2000)
  for k, v in (smoke if args.smoke else full).items():
    setattr(args, k, v)
  if args.smoke:
    args.out = args.out / "smoke"
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  args.out.mkdir(parents=True, exist_ok=True)
  if args.replot:
    res = json.loads((args.out / "results.json").read_text())
    for path in plot(res["one_step"], res["multi_step"], args.out):
      log.info("saved %s", path)
    return
  torch.manual_seed(0)
  log.info("config: %s", {k: v for k, v in vars(args).items() if k != "out"})

  t0 = time.perf_counter()
  sanity_checks()
  one = one_step(args)
  ms = multi_step(args)
  results = {"config": {k: str(v) for k, v in vars(args).items()}, "one_step": one, "multi_step": ms,
             "wall_time_s": time.perf_counter() - t0}
  (args.out / "results.json").write_text(json.dumps(results, indent=1, default=float))
  res = json.loads((args.out / "results.json").read_text())
  for path in plot(res["one_step"], res["multi_step"], args.out):
    log.info("saved %s", path)
  log.info("total wall time %.0f s", time.perf_counter() - t0)


if __name__ == "__main__":
  main()
