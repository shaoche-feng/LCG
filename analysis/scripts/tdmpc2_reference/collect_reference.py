"""Reference trajectories from an official pretrained single-task TD-MPC2 checkpoint (evaluation only).

TD-MPC2 acts in its own DMC env (envs/dmcontrol.py of the official repo: suite.load(domain, task, random=seed),
action repeat 2, 500 decisions, flattened state observation) and plans with eval_mode=True (MPPI mean), torch seed
= reset seed. The pilot's DMControlEnv (env.train of the pilot milestone manifest: 64x64 RGB, camera, action repeat,
label tasks) is stepped in lockstep with the same seed and actions; at every step the two physics states must be
identical and TD-MPC2's reward must equal the pilot env's reward of the same task. Recorded per episode (npz):
  frames   (T+1, 64, 64, 3) uint8   pilot env observations: frame t is the state before action t
  actions  (T, A) float32           executed action t
  rewards  (T, K) float64           true task rewards of transition t (frame t -> t+1), ordered as task_names
  qpos/qvel (T+1, ...)              simulator state of frame t
  state_obs (T+1, D) float32        TD-MPC2's input at frame t
Alignment checks after collection: (1) a fresh pilot env with the same seed replaying the recorded actions
reproduces every frame and reward bit for bit; (2) re-rendering each recorded qpos/qvel reproduces its frame.

Usage: python collect_reference.py --tdmpc2 <repo>/tdmpc2 --rf-src <rf repo>/src --milestone <pilot milestone>
           --task cartpole-balance --checkpoint <dir>/cartpole-balance-1.pt --out <dir> [--seeds 1001 1002 1003 1004]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--tdmpc2", required=True)
p.add_argument("--rf-src", required=True)
p.add_argument("--milestone", required=True, help="pilot milestone whose manifest env defines frames/repeat/labels")
p.add_argument("--task", required=True, help="TD-MPC2 task name, e.g. cartpole-balance-sparse")
p.add_argument("--checkpoint", required=True)
p.add_argument("--out", required=True)
p.add_argument("--seeds", type=int, nargs="+", default=[1001, 1002, 1003, 1004])
args = p.parse_args()

out = Path(args.out)
if out.exists() and any(out.iterdir()):
    raise SystemExit(f"{out} exists and is not empty")
out.mkdir(parents=True, exist_ok=True)

# ---------------- TD-MPC2 (official code, unmodified) ----------------
sys.path.insert(0, str(Path(args.tdmpc2).resolve()))
import torch  # noqa: E402
import hydra.utils  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

hydra.utils.get_original_cwd = os.getcwd  # parse_cfg only uses it for work_dir
from common.parser import parse_cfg  # noqa: E402
from common.seed import set_seed  # noqa: E402
from envs import make_env  # noqa: E402
from tdmpc2 import TDMPC2  # noqa: E402

base = OmegaConf.load(Path(args.tdmpc2) / "config.yaml")
base.pop("defaults", None)
base.task, base.obs, base.model_size, base.checkpoint = args.task, "state", 5, str(Path(args.checkpoint).resolve())
base.compile, base.save_video, base.enable_wandb = False, False, False


def tdmpc2_cfg(seed):
    c = base.copy()
    c.seed = seed
    return parse_cfg(c)


cfg0 = tdmpc2_cfg(args.seeds[0])
make_env(cfg0)  # fills obs_shape, action_dim, episode_length
agent = TDMPC2(cfg0)
_raw = torch.load(cfg0.checkpoint, map_location="cpu", weights_only=False)
ckpt_metadata = _raw.get("metadata")
# Only checkpoints in the layout the official code loads (NormedLinear keys) are used: some released files use an
# older Sequential layout that the official loader cannot read, and renaming their keys gave a broken controller.
assert "_encoder.state.0.weight" in _raw["model"], f"{cfg0.checkpoint} is in the old release layout; use another seed"
_state = dict(_raw["model"])
_filled = [k for k in ("log_std_min", "log_std_dif") if k not in _state]
_target = agent.model.state_dict()
for _k in _filled:  # config-derived constant buffers of the current code (cfg log_std_min / log_std_max)
    _state[_k] = _target[_k].cpu()
agent.load({k: v.to(next(agent.model.parameters()).device) for k, v in _state.items()})  # official load (strict)
ckpt_sha = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()

# ---------------- pilot env ----------------
# The pilot repo's envs package has the same name as TD-MPC2's: load its DMControlEnv module by path
# (dm_control_env.py imports only external packages).
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("pilot_dm_control_env", Path(args.rf_src) / "envs" / "dm_control_env.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
DMControlEnv = _mod.DMControlEnv


def td_physics(e):
    while not hasattr(e, "physics"):
        e = e.env
    return e.physics

manifest = json.loads((Path(args.milestone) / "manifest.json").read_text())
env_cfg = {k: v for k, v in manifest["model"]["env"]["train"].items() if k != "type"} \
    if "train" in manifest["model"]["env"] else {k: v for k, v in manifest["model"]["env"].items() if k != "type"}
env_cfg["task_names"] = list(env_cfg["task_names"])
domain, ref_task = args.task.split("-", 1)
ref_task = ref_task.replace("-", "_")
assert env_cfg["domain_name"] == domain, (env_cfg, args.task)
tasks = env_cfg["task_names"]
k_ref = tasks.index(ref_task)


def pilot_env(seed):
    e = DMControlEnv(**env_cfg, seed=seed, record_physical_state=True)
    return e


summary = dict(task=args.task, reference_task=ref_task, task_names=tasks, checkpoint=str(Path(args.checkpoint).resolve()),
               checkpoint_sha256=ckpt_sha, checkpoint_metadata=ckpt_metadata,
               checkpoint_layout="native (official loader, no key changes)", constant_buffers_filled=_filled, tdmpc2_model_size=5, tdmpc2_planning="MPPI, eval_mode=True (mean action)",
               tdmpc2_cfg={k: getattr(cfg0, k) for k in ("horizon", "iterations", "num_samples", "num_elites",
                                                           "num_pi_trajs", "temperature", "min_std", "max_std",
                                                           "episode_length", "action_dim")},
               pilot_env=env_cfg, milestone=str(Path(args.milestone).resolve()), seeds=args.seeds,
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), episodes=[])
for seed in args.seeds:
    t0 = time.time()
    cfg = tdmpc2_cfg(seed)
    td_env = make_env(cfg)
    set_seed(seed)
    env = pilot_env(seed)
    img, info = env.reset(seed=seed)
    obs = td_env.reset()
    tdp = td_physics(td_env)
    state_diff = max(np.abs(tdp.data.qpos - info["qpos"]).max(), np.abs(tdp.data.qvel - info["qvel"]).max())
    frames, actions, rewards, qpos, qvel, state_obs, td_rewards = [img], [], [], [info["qpos"]], [info["qvel"]], [obs.numpy()], []
    t, done = 0, False
    while not done:
        action = agent.act(obs, t0=t == 0, eval_mode=True)
        a = action.numpy().astype(np.float32)
        obs, r_td, done, _ = td_env.step(action)
        img, _, term, trunc, info = env.step(a)
        frames.append(img)
        actions.append(a)
        rewards.append(info["task_rewards"])
        td_rewards.append(float(r_td))
        qpos.append(info["qpos"])
        qvel.append(info["qvel"])
        state_obs.append(obs.numpy())
        state_diff = max(state_diff, np.abs(tdp.data.qpos - info["qpos"]).max(), np.abs(tdp.data.qvel - info["qvel"]).max())
        t += 1
        if term:
            raise RuntimeError("pilot env terminated early")
    env.close()
    rewards = np.array(rewards)
    qpos, qvel = np.array(qpos), np.array(qvel)
    # lockstep checks: same reward for the reference task; same final physics state
    reward_diff = float(np.abs(rewards[:, k_ref] - np.array(td_rewards)).max())
    assert state_diff == 0, f"TD-MPC2 env and pilot env physics diverged (max abs diff {state_diff})"
    assert reward_diff < 1e-5, f"TD-MPC2 reward (float32 tensor) differs from pilot env's {ref_task} reward by {reward_diff}"
    assert t == len(actions) and trunc, (t, trunc)
    frames = np.stack(frames)
    actions = np.stack(actions)
    # alignment check 1: fresh env replaying recorded actions
    env = pilot_env(seed)
    img, _ = env.reset(seed=seed)
    replay_ok = np.array_equal(img, frames[0])
    for i, a in enumerate(actions):
        img, _, _, _, info = env.step(a)
        replay_ok &= np.array_equal(img, frames[i + 1]) and np.array_equal(info["task_rewards"], rewards[i])
    # alignment check 2: re-render recorded states
    physics = env._dm_env.physics
    render_ok = True
    for i in range(0, len(frames), 25):
        with physics.reset_context():
            physics.data.qpos[:] = qpos[i]
            physics.data.qvel[:] = qvel[i]
        render_ok &= np.array_equal(physics.render(height=env.size, width=env.size, camera_id=env.camera_id), frames[i])
    env.close()
    np.savez_compressed(out / f"seed_{seed}.npz", frames=frames, actions=actions, rewards=rewards, qpos=qpos,
                        qvel=qvel, state_obs=np.stack(state_obs).astype(np.float32), task_names=np.array(tasks))
    ep = dict(seed=seed, decisions=len(actions), returns=dict(zip(tasks, rewards.sum(0).tolist())),
              reference_return=float(rewards[:, k_ref].sum()), tdmpc2_env_return=float(sum(td_rewards)),
              reward_max_abs_diff_vs_tdmpc2_env=reward_diff, state_max_abs_diff_vs_tdmpc2_env=float(state_diff),
              replay_reproduces_frames_and_rewards=bool(replay_ok), rerender_reproduces_frames=bool(render_ok),
              wall_s=time.time() - t0)
    summary["episodes"].append(ep)
    print(json.dumps(ep), flush=True)
(out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
