"""Record Shadow Baoding transitions from a RoTO checkpoint (LAT-48; runs inside the RoTO image).

Setup as in roto_eval.py. Env i gets Gaussian action noise with std NOISE_STDS[i % 4], added
to the policy's deterministic action. All tensors are (steps, envs, ...) float32 unless noted:

  state            full state before the step (layout: dodo_contact_wm.roto.baoding)
  next_state       post-physics state, before the goal update and before any env reset
  prop, tactile    newest observation frame the policy saw (tactile is binary)
  next_force       contact force norm per sensor (N), post-physics, before any reset
  action_intended  deterministic policy action;  action  the executed, noisy action
  reward; terminated, truncated (bool)

Isaac Lab resets done envs inside step(), so next_state is captured by wrapping _get_rewards.
With --swap_touch the policy in env i sees the touch of env i - 4 (same noise std), so its
actions carry no private information about env i's contacts (LAT-49). "tactile" in the data is
always env i's own touch. The step after a done one starts a new episode. Split train/test by env, which keeps episodes
whole. Also writes checks.json: our reward, goal rule and termination against the simulator.
"""

import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--robot", default=None)
parser.add_argument("--agent_cfg", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=1200)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--swap_touch", action="store_true", help="feed the policy another env's touch")
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.video = False
sys.argv = [sys.argv[0]] + hydra_args
simulation_app = AppLauncher(args_cli).app

import logging  # noqa: E402

import torch  # noqa: E402
from common_utils import (  # noqa: E402
  LOG_PATH,
  load_hand_task_agent_cfg,
  make_env,
  make_models,
  register_hand_task_to_hydra,
  resolve_gym_env_id,
  set_seed,
  update_env_cfg,
)
from isaaclab.utils import update_dict  # noqa: E402

from multimodal_rl.rl.ppo import PPO, PPO_DEFAULT_CONFIG  # noqa: E402
from multimodal_rl.tools.writer import Writer  # noqa: E402

from dodo_contact_wm.roto import baoding as B  # noqa: E402

log = logging.getLogger("roto_record")
NOISE_STDS = (0.0, 0.05, 0.1, 0.2)


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
  args_cli.gym_env_id = resolve_gym_env_id(args_cli.task, args_cli.robot)
  env_cfg, agent_cfg = register_hand_task_to_hydra(args_cli.task, args_cli.robot, "default_cfg")
  agent_cfg = update_dict(
    agent_cfg, load_hand_task_agent_cfg(args_cli.task, args_cli.robot, args_cli.agent_cfg)
  )
  agent_cfg["seed"] = args_cli.seed
  set_seed(args_cli.seed)
  agent_cfg["log_path"] = LOG_PATH
  agent_cfg["experiment"]["video_dir"] = None
  env_cfg = update_env_cfg(args_cli, env_cfg, agent_cfg)
  writer = Writer(agent_cfg, play=True)
  env_cfg.num_eval_envs = 0
  env = make_env(agent_cfg, env_cfg, writer, args_cli)

  dtype = torch.float32
  policy, value, encoder, value_preprocessor = make_models(env, env_cfg, agent_cfg, dtype)
  ppo_cfg = PPO_DEFAULT_CONFIG.copy()
  ppo_cfg.update(agent_cfg["agent"])
  agent = PPO(encoder, policy, value, value_preprocessor, memory=None, cfg=ppo_cfg,
              observation_space=env.observation_space, action_space=env.action_space,
              device=env.device, writer=writer, ssl_task=None, dtype=dtype,
              debug=agent_cfg["experiment"]["debug"])
  agent.load(args_cli.checkpoint)
  log.info("loaded %s", args_cli.checkpoint)

  raw = env.unwrapped
  num_joints = raw.robot.num_joints
  assert num_joints == B.SHADOW_NUM_JOINTS, num_joints
  post = {}
  get_rewards = raw._get_rewards

  def get_rewards_and_capture():
    post["next_state"] = B.read_full_state(raw)
    post["next_force"] = torch.linalg.vector_norm(raw.robot_contact_sensor.data.net_forces_w, dim=-1)
    return get_rewards()

  raw._get_rewards = get_rewards_and_capture

  stds = torch.tensor(NOISE_STDS, device=env.device)[torch.arange(env.num_envs, device=env.device) % 4]
  data: dict[str, torch.Tensor] = {}
  aux_err = 0.0  # goal rule vs simulator, max over steps and envs
  with torch.inference_mode():
    obs, _ = env.reset(hard=True)
    for t in range(args_cli.steps):
      policy_obs = obs
      if args_cli.swap_touch:
        own = obs["policy"]["tactile"]
        other = type(own)([f.roll(4, 0) for f in own._frames])
        policy_obs = {**obs, "policy": {**obs["policy"], "tactile": other}}
      mean = agent.policy.act(encoder(policy_obs), deterministic=True)[0]
      action = mean + stds[:, None] * torch.randn_like(mean)
      row = {"state": B.read_full_state(raw), "prop": obs["policy"]["prop"][-1],
             "tactile": obs["policy"]["tactile"][-1], "action_intended": mean, "action": action}
      obs, reward, terminated, truncated, _ = env.step(action)
      row |= {**post, "reward": reward[:, 0], "terminated": terminated[:, 0], "truncated": truncated[:, 0]}
      # _reset_idx leaves goals and latches alone, so this holds for done envs too.
      sim_aux = B.read_full_state(raw)[:, : B.AUX_DIM]
      aux_err = max(aux_err, (B.goal_update(post["next_state"]) - sim_aux).abs().max().item())
      for k, v in row.items():
        if t == 0:
          data[k] = torch.empty((args_cli.steps, *v.shape), dtype=v.dtype)
          log.info("%s %s %s", k, tuple(data[k].shape), v.dtype)
        data[k][t] = v.cpu()

  s, ns = data["state"], data["next_state"]
  done = data["terminated"] | data["truncated"]
  reward_err = (B.baoding_reward(ns) - data["reward"]).abs()
  term = B.baoding_term_prob(ns, softness=1e-6) > 0.5
  cont = ~done[:-1]  # steps whose next row continues the same episode
  avg_vel = (ns[..., B.BALL_POS] - s[..., B.BALL_POS]) / B.DT
  v0, v1 = s[..., B.BALL_LIN_VEL], ns[..., B.BALL_LIN_VEL]
  c = (B.DECIMATION + 1) / (2 * B.DECIMATION)
  checks = {
    "num_joints": num_joints, "joint_names": raw.robot.joint_names,
    "sensor_names": raw.robot_contact_sensor.body_names,
    "finite": all(bool(v.isfinite().all()) for v in data.values()),
    "reward_abs_err_max": reward_err.max().item(),
    "reward_mismatch_frac": (reward_err > 1e-4).float().mean().item(),
    "goal_bonus_frac": (data["reward"] > 5).float().mean().item(),
    "goal_rule_abs_err_max": aux_err,
    "termination_mismatch_frac": (term != data["terminated"]).float().mean().item(),
    "state_continuity_abs_err_max": (s[1:] - ns[:-1])[..., B.AUX_DIM :][cont].abs().max().item(),
    "ball_pos_integration_err_m": {
      "median": (v0 + c * (v1 - v0) - avg_vel).mul(B.DT).abs().median().item(),
      "no_motion_median": avg_vel.mul(B.DT).abs().median().item()},
    "contact_frac_per_sensor": data["tactile"].mean((0, 1)).tolist(),
    "per_noise_std": {
      str(std): {"reward_per_step": data["reward"][:, k::4].mean().item(),
                 "goal_switches_per_600_steps": 600 * (data["reward"][:, k::4] > 5).float().mean().item(),
                 "terminated": int(data["terminated"][:, k::4].sum()),
                 "truncated": int(data["truncated"][:, k::4].sum())}
      for k, std in enumerate(NOISE_STDS)},
  }
  log.info("checks %s", json.dumps(checks, indent=1))
  meta = {"checkpoint": args_cli.checkpoint, "seed": args_cli.seed, "swap_touch": args_cli.swap_touch, "noise_stds": NOISE_STDS,
          "env_noise_std": stds.cpu(), "joint_names": raw.robot.joint_names,
          "sensor_names": raw.robot_contact_sensor.body_names,
          "actuated_dof_indices": list(raw.actuated_dof_indices),
          "joint_pos_lower": raw.robot_joint_pos_lower_limits.cpu(),
          "joint_pos_upper": raw.robot_joint_pos_upper_limits.cpu()}
  torch.save({"data": data, "meta": meta}, args_cli.out)
  with open(args_cli.out + ".checks.json", "w") as f:
    json.dump(checks, f, indent=1)
  logging.shutdown()
  os._exit(0)  # simulation_app.close() hangs (see roto_train_bench.py)


if __name__ == "__main__":
  main()
