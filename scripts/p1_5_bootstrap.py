"""What does the critic say at the end of an imagined window, and what really happens? (LAT-51, offline)

From real states 8 steps apart, the policy acts in the world model for h steps. Compares, in RoTO units and
discounted to the start, the return the policy is trained on (imagined reward + critic at the imagined end
state) with the real return to the first drop. Reads outputs/p1_5/rollouts/<run>.pt and <run>/checkpoint.pt.

  uv run python scripts/p1_5_bootstrap.py real_r64_p1 fix_r64_p1
"""

import sys

import torch
from p1_5_divergence import apart, fell, rollout

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.roto.baoding_wm_env import StateMLP
from dodo_contact_wm.supermimic.models import Dynamics

GAMMA, USED, H, DEVICE = 0.99, 300, 32, "mps"  # later starts have a return cut short by the end of the recording


def reward(prev: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
  return B.baoding_reward(torch.cat([prev[..., : B.AUX_DIM], new[..., B.AUX_DIM :]], -1))


@torch.no_grad()
def analyse(run: str) -> None:
  d = torch.load(f"outputs/p1_5/rollouts/{run}.pt")
  ckpt = torch.load(f"outputs/p1_5/{run}/checkpoint.pt", map_location=DEVICE, weights_only=False)
  rep = B.BaodingRepresentation().to(DEVICE)
  dyn = Dynamics(rep, 20, 1, torch.ones(20), torch.zeros(20), (2048, 2048, 2048)).to(DEVICE)
  actor = StateMLP(rep.full_state_dim, (2048, 1024, 512, 256), 20, squash=True).to(DEVICE)
  critic = StateMLP(rep.full_state_dim, (256, 128), 1, squash=False).to(DEVICE)
  for m, key in ((dyn, "dynamics"), (actor, "actor"), (critic, "critic")):
    m.load_state_dict(ckpt[key])
    m.eval()

  def value(s: torch.Tensor) -> torch.Tensor:
    return torch.cat([critic(c.to(DEVICE)).squeeze(-1).cpu() for c in s.split(16384)]) / B.DT

  E, T, N = d["terminated"].shape
  r, done = reward(d["state"], d["next_state"]), d["terminated"] | d["truncated"]
  ret, g = torch.zeros_like(r), torch.zeros(E, N)
  for t in reversed(range(T)):
    g = r[:, t] + GAMMA * g * ~done[:, t]
    ret[:, t] = g
  e, t, n = (x.flatten() for x in torch.meshgrid(torch.arange(E), torch.arange(0, USED, 8), torch.arange(N), indexing="ij"))
  start, real_ret = d["state"][e, t, n], ret[e, t, n]
  pred = torch.cat([rollout(dyn, s.to(DEVICE), lambda _, s: actor(s), H)[0].cpu() for s in start.split(8192)])
  prev = torch.cat([start[:, None], pred[:, :-1]], 1)
  i_dropped = (fell(pred) | apart(pred)).long().cumsum(1) > 0
  i_before = torch.cat([torch.zeros(len(pred), 1, dtype=torch.bool), i_dropped[:, :-1]], 1)
  i_rew = (reward(prev, pred) * ~i_before * GAMMA ** torch.arange(H)).cumsum(1)
  k = torch.arange(H)
  r_dropped = d["terminated"][e[:, None], t[:, None] + k, n[:, None]].long().cumsum(1) > 0
  print(f"\n{run}: {len(e)} starts, mean real return {real_ret.mean():.1f}, critic at the start {value(start).mean():.1f}, "
        f"corr {torch.corrcoef(torch.stack([value(start), real_ret]))[0, 1]:.2f}")
  for h in (1, 4, 8, 16, 32):
    v, gone, alive = value(pred[:, h - 1]), r_dropped[:, h - 1], ~i_dropped[:, h - 1]
    total = i_rew[:, h - 1] + GAMMA**h * v * alive
    rv = value(d["next_state"][e, t + h - 1, n])
    missed = gone & alive
    print(f"  h={h:2d}: trained-on return {total.mean():5.1f} (imagined reward {i_rew[:, h - 1].mean():4.1f}), corr with real "
          f"{torch.corrcoef(torch.stack([total, real_ret]))[0, 1]:.2f} | really dropped by then {gone.float().mean():.2f}, unseen by the model "
          f"{missed.float().mean():.2f}; critic at the end state, if really dropped but unseen: {v[missed].mean():5.1f} (truth 0) | "
          f"neither dropped: imagined {v[~gone & alive].mean():.1f}, real {rv[~gone & alive].mean():.1f}")


for name in sys.argv[1:]:
  analyse(name)
