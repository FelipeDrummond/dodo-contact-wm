"""Does a value critic fitted to real returns see drops coming? (LAT-51, offline)

Fits the loop's critic architecture to the real discounted return (to the first drop) of
outputs/p1_5/rollouts/<run>.pt on 3/4 of the envs and compares it with the loop's own critic, which was trained
on imagined rollouts, on the other envs. Frozen policy. Values are in RoTO reward units.

  uv run python scripts/p1_5_real_critic.py fix_r64_p1 fix_r16_p4
"""

import sys

import torch

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.roto.baoding_wm_env import StateMLP

GAMMA, USED = 0.99, 300  # later steps have a return cut short by the end of the recording


def critic(dim: int) -> StateMLP:
  return StateMLP(dim, (256, 128), 1, squash=False)


for run in sys.argv[1:]:
  torch.manual_seed(0)
  d = torch.load(f"outputs/p1_5/rollouts/{run}.pt")
  state, term = d["state"], d["terminated"]
  D, (E, T, N) = state.shape[-1], term.shape
  reward = B.baoding_reward(torch.cat([state[..., : B.AUX_DIM], d["next_state"][..., B.AUX_DIM :]], -1))
  ret, to_drop = torch.zeros_like(reward), torch.full((E, T, N), 10**6)
  g, c = torch.zeros(E, N), torch.full((E, N), 10**6)
  for t in reversed(range(T)):
    g = reward[:, t] + GAMMA * g * ~(term[:, t] | d["truncated"][:, t])
    c = torch.where(term[:, t], 1, c + 1)
    ret[:, t], to_drop[:, t] = g, c
  own = critic(D)
  own.load_state_dict(torch.load(f"outputs/p1_5/{run}/checkpoint.pt", map_location="cpu", weights_only=False)["critic"])
  cut = 3 * N // 4
  x, y = state[:, :USED, :cut].flatten(0, 2), ret[:, :USED, :cut].flatten()
  real = critic(D).to("mps")
  real.normalizer.update(x.to("mps"))
  real.eval()
  own.eval()
  opt = torch.optim.AdamW(real.mlp.parameters(), lr=1e-3, weight_decay=1e-2)
  for _ in range(4000):
    i = torch.randint(len(x), (4096,))
    loss = (real(x[i].to("mps")).squeeze(-1) - y[i].to("mps")).pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
  xt, yt, dt = state[:, :USED, cut:].flatten(0, 2), ret[:, :USED, cut:].flatten(), to_drop[:, :USED, cut:].flatten()
  with torch.no_grad():
    v = {"imagined-data critic": own(xt).squeeze(-1) / B.DT, "real-data critic": real.cpu()(xt).squeeze(-1)}
  print(run, f"all states: real return {yt.mean():.1f}")
  for name, p in v.items():
    corr = torch.corrcoef(torch.stack([p, yt]))[0, 1]
    near = {k: f"{p[dt == k].mean():.1f}" for k in (1, 4, 8, 12, 16, 24, 32)}
    print(f"  {name}: mean {p.mean():.1f}, correlation with real return {corr:.2f}, k steps before a drop {near}, "
          f"no drop within 100 steps {p[dt > 100].mean():.1f}")
  print("  real return:", {k: f"{yt[dt == k].mean():.1f}" for k in (1, 4, 8, 12, 16, 24, 32)}, f"no drop within 100 {yt[dt > 100].mean():.1f}")
