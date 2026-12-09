"""P1.4 (LAT-50): open-loop accuracy of SuperMimic's world model on the Baoding dataset (LAT-48).

Trains the ported ``Dynamics`` + ``WorldModelLearner`` with SuperMimic's settings (3 x 2048 MLP,
8-frame windows, batch 2048, lr 2e-4) and scores open-loop rollouts from held-out envs.

Variants:
  executed     conditioned on the executed action
  intended     conditioned on the policy's action before the added noise (LAT-41)
  no_trial37   as executed, with policy trial37 left out of training

Run through modal_apps/p1_4_world_model.py, or on its own:
  python scripts/p1_4_world_model.py --data <dir with .pt files> --variant executed --seed 0 --out <dir>
"""

import argparse
import json
import logging
import time
from pathlib import Path

import torch
from tensordict import TensorDict

from dodo_contact_wm.roto import baoding as B
from dodo_contact_wm.supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from dodo_contact_wm.supermimic.models import Dynamics
from dodo_contact_wm.supermimic.replay_buffer import FieldSpec, ReplayBuffer

log = logging.getLogger("p1_4")
POLICIES = ("blind", "trial37", "failed_s0")
TEST_ENV_START = 448  # test = envs 448-511 (docs/decisions.md, LAT-48)
HORIZONS = (1, 2, 4, 8, 16, 32, 60)
POLICY_HORIZON = 32  # SuperMimic's BPTT horizon
NUM_ACTIONS, NUM_SENSORS = 20, 17
SCHEMA = {
  "state": FieldSpec(B.JOINT_OFFSET + 2 * B.SHADOW_NUM_JOINTS),
  "action": FieldSpec(NUM_ACTIONS),
  "intended_action": FieldSpec(NUM_ACTIONS),
  "tactile": FieldSpec(NUM_SENSORS),
  "reward": FieldSpec(),
  "sim_ctx": FieldSpec(1),  # unused by this task; the learner expects the key
  "terminated": FieldSpec(dtype=torch.bool),
  "truncated": FieldSpec(dtype=torch.bool),
}


def make_buffer(data_dir: Path, policies: tuple[str, ...], envs: slice, device: str) -> ReplayBuffer:
  parts = []
  for p in policies:
    d = torch.load(data_dir / f"{p}.pt", mmap=True)["data"]
    d["intended_action"] = d["action_intended"]
    d["sim_ctx"] = torch.zeros(*d["reward"].shape, 1)
    parts.append({k: d[k][:, envs].to(device) for k in SCHEMA})
  data = {k: torch.cat([x[k] for x in parts], dim=1) for k in SCHEMA}  # (T, N, ...)
  T, N = data["reward"].shape
  buf = ReplayBuffer(SCHEMA, buffer_size=T, num_envs=N, device=device)
  for t in range(T):
    buf.insert(TensorDict({k: v[t] for k, v in data.items()}, batch_size=[N]))
  log.info("%s envs %s: %d steps x %d envs", policies, envs, T, N)
  return buf


def ball_err_mm(pred_rep: torch.Tensor, true_rep: torch.Tensor) -> torch.Tensor:
  """(..., rep_dim) x 2 -> (...,) Euclidean position error, mean of the two balls, in mm."""
  o = B.AUX_DIM
  e = (pred_rep - true_rep)[..., B.BALL_POS.start - o : B.BALL_POS.stop - o]
  return 1000 * e.unflatten(-1, (2, 3)).norm(dim=-1).mean(-1)


@torch.no_grad()
def rollout(dyn: Dynamics, w: TensorDict, key: str, true_joints: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
  """Open loop over window ``w`` (B, H+1): predicted rep states (B, H, D), rewards (B, H).

  ``true_joints`` replaces the predicted joint state by the true one after every step, to see
  whether the ball errors come from the joints.
  """
  rep, aux = w["state"][:, 0, B.AUX_DIM :], w["state"][:, 0, : B.AUX_DIM]
  reps, rewards = [], []
  for k in range(w.shape[1] - 1):
    next_aux, rep = dyn(rep, w[key][:, k], aux, w["sim_ctx"][:, 0])
    rewards.append(B.baoding_reward(torch.cat([aux, rep], dim=-1)))  # pre-update aux
    aux = next_aux
    reps.append(rep)
    if true_joints:
      j = B.JOINT_OFFSET - B.AUX_DIM
      rep = torch.cat([rep[:, :j], w["state"][:, k + 1, B.JOINT_OFFSET :]], dim=-1)
  return torch.stack(reps, 1), torch.stack(rewards, 1)


def baselines(w: TensorDict) -> dict[str, torch.Tensor]:
  rep0 = w["state"][:, 0, B.AUX_DIM :]
  H, o = w.shape[1] - 1, B.AUX_DIM
  still = rep0[:, None].repeat(1, H, 1)
  const_vel = still.clone()
  t = B.DT * torch.arange(1, H + 1, device=rep0.device)[None, :, None]
  const_vel[..., B.BALL_POS.start - o : B.BALL_POS.stop - o] += (
    t * rep0[:, None, B.BALL_LIN_VEL.start - o : B.BALL_LIN_VEL.stop - o]
  )
  return {"still": still, "const_vel": const_vel}


def score(pred: torch.Tensor, w: TensorDict) -> dict:
  true = w["state"][:, 1:, B.AUX_DIM :]
  err = ball_err_mm(pred, true)  # (B, H)
  j = slice(B.JOINT_OFFSET - B.AUX_DIM, B.JOINT_OFFSET - B.AUX_DIM + B.SHADOW_NUM_JOINTS)
  joint = (pred - true)[..., j].abs().mean(-1)
  changed = (w["tactile"][:, 1] != w["tactile"][:, 0]).any(-1)  # any sensor flips in the first step
  out = {"contact_change_frac": changed.float().mean().item(),
         "one_step_ball_mm_contact_change": err[changed, 0].mean().item(),
         "one_step_ball_mm_no_change": err[~changed, 0].mean().item()}
  for h in HORIZONS:
    out[f"h{h}"] = {"ball_mm_mean": err[:, h - 1].mean().item(), "ball_mm_median": err[:, h - 1].median().item(),
                    "ball_within_10mm": (err[:, h - 1] < 10).float().mean().item(),
                    "joint_rad": joint[:, h - 1].mean().item()}
  return out


def score_rewards(pred: torch.Tensor, w: TensorDict) -> dict:
  """Does the model foresee goal bonuses within SuperMimic's policy horizon?"""
  true, pred = w["reward"][:, :POLICY_HORIZON], pred[:, :POLICY_HORIZON]
  t, p = (true > 5).any(1), (pred > 5).any(1)
  ret = torch.stack([true.sum(1), pred.sum(1)])
  return {"true_bonus_frac": t.float().mean().item(), "pred_bonus_frac": p.float().mean().item(),
          "bonus_recall": (t & p).sum().item() / max(t.sum().item(), 1),
          "bonus_precision": (t & p).sum().item() / max(p.sum().item(), 1),
          "return_corr": torch.corrcoef(ret)[0, 1].item()}


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
  ap = argparse.ArgumentParser()
  ap.add_argument("--data", type=Path, required=True)
  ap.add_argument("--variant", choices=("executed", "intended", "no_trial37"), required=True)
  ap.add_argument("--seed", type=int, required=True)
  ap.add_argument("--updates", type=int, default=3000, help="learner updates of 10 gradient steps")
  ap.add_argument("--window", type=int, default=8, help="training window in frames (SuperMimic: 8)")
  ap.add_argument("--out", type=Path, required=True)
  args = ap.parse_args()
  device = "cuda" if torch.cuda.is_available() else "cpu"
  args.out.mkdir(parents=True, exist_ok=True)

  train_policies = tuple(p for p in POLICIES if not (args.variant == "no_trial37" and p == "trial37"))
  key = "intended_action" if args.variant == "intended" else "action"
  train = make_buffer(args.data, train_policies, slice(0, TEST_ENV_START), device)

  torch.manual_seed(1234)  # the same test windows for every variant and seed
  test, noise = {}, {}
  for p in POLICIES:
    buf = make_buffer(args.data, (p,), slice(TEST_ENV_START, None), device)
    test[p] = buf.sample(max(HORIZONS) + 1, 4096)
    noise[p] = (test[p]["action"] - test[p]["intended_action"]).std(dim=(1, 2))  # (B,) about the env's std

  torch.manual_seed(args.seed)
  rep = B.BaodingRepresentation().to(device)
  dyn = Dynamics(rep, NUM_ACTIONS, 1, torch.ones(NUM_ACTIONS), torch.zeros(NUM_ACTIONS), (2048, 2048, 2048)).to(device)
  cfg = WorldModelLearnerCfg(action_key=key, horizon=args.window)
  learner = WorldModelLearner(dyn, rep, cfg, device=device)
  learner.update_normalization(train._storage["state"], train._storage[key])

  curve, t0 = [], time.time()
  for i in range(1, args.updates + 1):
    stats = learner.update([train.sample(cfg.horizon, cfg.batch_size) for _ in range(cfg.num_batches)])
    if i % max(args.updates // 10, 1) == 0:
      stats = {k: v.item() for k, v in stats.items()}
      dyn.eval()
      test_err = {p: ball_err_mm(rollout(dyn, w, key)[0], w["state"][:, 1:, B.AUX_DIM :]).mean(0) for p, w in test.items()}
      curve.append({"update": i, "wall_s": time.time() - t0, **stats,
                    **{f"{p}_ball_mm_h{h}": e[h - 1].item() for p, e in test_err.items() for h in (1, 8, 32)}})
      log.info("%s", json.dumps(curve[-1]))

  dyn.eval()
  results = {}
  for p, w in test.items():
    pred, pred_reward = rollout(dyn, w, key)
    results[p] = {"model": score(pred, w), "reward": score_rewards(pred_reward, w),
                  "model_true_joints": score(rollout(dyn, w, key, true_joints=True)[0], w),
                  **{name: score(b, w) for name, b in baselines(w).items()}}
    for name, m in (("noise_0", noise[p] < 1e-6), ("noise_0.2", noise[p] > 0.15)):
      err = ball_err_mm(pred[m], w["state"][m, 1:, B.AUX_DIM :]).mean(0)
      results[p][name] = {f"h{h}": err[h - 1].item() for h in HORIZONS}
  torch.save(dyn.state_dict(), args.out / "dynamics.pt")
  (args.out / "result.json").write_text(json.dumps(
    {"variant": args.variant, "seed": args.seed, "window": args.window, "updates": args.updates, "train_s": time.time() - t0,
     "curve": curve, "results": results}, indent=1))


if __name__ == "__main__":
  main()
