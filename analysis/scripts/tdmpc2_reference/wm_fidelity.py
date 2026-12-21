"""Frozen 100k world model + downstream-pilot reward heads on TD-MPC2 reference clips (evaluation only).

Adapted from analysis/scripts/denoising_steps/denoising_steps_rollout.py (open-loop rollout of recorded actions with
paired initial noise, reward head burned in over the prompt window), with the reward-free pilot's models:
  denoiser  milestone steps_100000 member `initialization.member_index` of the downstream pilot config, loaded with
            the pilot's load_milestone (checksums verified, files read in place); its sha256 must equal the downstream
            summary's member_sha256
  sampler   the downstream pilot's world_model_env.diffusion_sampler, used unmodified (DiffusionSampler.sample with
            the initial noise given: with s_churn = 0 that noise is the only randomness, so diffusion seeds match
            across methods exactly)
  heads     every task head rew_end_model.pt of that downstream pilot (one per label task of the domain)
Per clip (clips.json of the reference): history = real frames t0-3..t0 and actions t0-3..t0-1 (reward head LSTM
burned in on the window's 3 real transitions, as WorldModelEnv does for replay prompts); the recorded actions
t0..t0+K-1 are replayed; after the history each model conditions on its own predicted frames. Every head scores
  real      the real next frames (teacher forced: real frames in the window)
  imagined  the model's predicted frames (its own window), same actions and burn-in.
Initial noise for imagined step k and noise seed s: torch.Generator(device).manual_seed(1000 * s + 7), K draws of
(3, 64, 64) in order (independent of method and clip).

Usage: python wm_fidelity.py --rf-src <rf>/src --method lcg --run <rf>/outputs/lcg/cartpole-balance/seed_0 \
           --refs <ref>/cartpole-balance [<ref>/cartpole-balance-sparse] --out <dir> [--noise-seeds 0 1 2]
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--rf-src", required=True)
p.add_argument("--method", required=True)
p.add_argument("--run", required=True)
p.add_argument("--refs", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--milestone-steps", default="steps_100000")
p.add_argument("--noise-seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--device", default="cuda:0")
args = p.parse_args()

sys.path.insert(0, str(Path(args.rf_src).resolve()))
import torch  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from agent import Agent  # noqa: E402
from data.milestone import load_milestone, state_sha256  # noqa: E402
from downstream_trainer import action_spec  # noqa: E402
from models.diffusion import DiffusionSampler  # noqa: E402

out = Path(args.out)
if out.exists() and any(out.iterdir()):
    raise SystemExit(f"{out} exists and is not empty")
(out / "predictions").mkdir(parents=True, exist_ok=True)
device = torch.device(args.device)
torch.backends.cudnn.deterministic = True
run = Path(args.run).resolve()
milestone_path = run / "milestones" / args.milestone_steps

# ---------------- downstream pilot: heads, denoiser selection, sampler ----------------
pilots = sorted(run.glob(f"downstream_pilot_*/{args.milestone_steps}"))
assert len(pilots) == 1, pilots
heads = {}
for d in sorted(pilots[0].glob("*/seed_0")):
    cfg = OmegaConf.load(d / "config.yaml")
    summ = json.loads((d / "summary.json").read_text())
    heads[d.parent.name] = dict(dir=d, cfg=cfg, summary=summ)
first = next(iter(heads.values()))["cfg"]


def sel(c, key):
    v = OmegaConf.select(c, key)
    return OmegaConf.to_container(v, resolve=True) if OmegaConf.is_config(v) else v


for name, h in heads.items():
    c = h["cfg"]
    assert Path(c.initialization.milestone_path).resolve() == milestone_path, (name, c.initialization.milestone_path)
    for key in ("world_model_env.diffusion_sampler", "initialization.member_index", "agent.denoiser",
                "agent.rew_end_model", "env.train"):
        assert sel(c, key) == sel(first, key), (name, key)
member_index = int(OmegaConf.select(first, "initialization.member_index", default=0))
sampler_cfg = instantiate(first.world_model_env.diffusion_sampler)
assert sampler_cfg.s_churn == 0, "matched initial noise requires s_churn = 0"
domain = first.env.train.domain_name
task_names = list(first.env.train.task_names)
milestone = load_milestone(milestone_path, next(iter(heads)), map_location=device, member_index=member_index)
member_sha = state_sha256(milestone.denoiser_state)
for name, h in heads.items():
    assert h["summary"]["milestone"]["member_sha256"] == member_sha, f"{name}: denoiser differs from the downstream pilot's"
agent = Agent(instantiate(first.agent, **action_spec(domain, next(iter(heads))))).to(device)
agent.denoiser.load_state_dict(milestone.denoiser_state)
agent.denoiser.eval().requires_grad_(False)
sampler = DiffusionSampler(agent.denoiser, sampler_cfg)
n_cond = first.agent.denoiser.inner_model.num_steps_conditioning
rew_models = {}
for name, h in heads.items():
    m = deepcopy(agent.rew_end_model)
    m.load_state_dict(torch.load(h["dir"] / "rew_end_model.pt", map_location=device, weights_only=True))
    rew_models[name] = m.eval().requires_grad_(False)
head_files = {name: dict(path=str(h["dir"] / "rew_end_model.pt"),
                         sha256=hashlib.sha256((h["dir"] / "rew_end_model.pt").read_bytes()).hexdigest())
              for name, h in heads.items()}


def to_float(frames_uint8):
    return torch.as_tensor(frames_uint8).float().div(255).mul(2).sub(1).permute(0, 3, 1, 2).contiguous()


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) / 2 * 255).round().byte().permute(0, 1, 3, 4, 2).cpu().numpy()


@torch.no_grad()
def imagine(obs0, act0, actions, noise):
    """Open-loop: (S, K, 3, 64, 64) predicted frames; each model feeds back its own frames."""
    S, K = noise.shape[:2]
    ob, ab = obs0.expand(S, -1, -1, -1, -1).clone(), act0.expand(S, -1, -1).clone()
    frames = []
    for k in range(K):
        ab[:, -1] = actions[k]
        nxt, _ = sampler.sample(ob, ab, noise=noise[:, k])
        frames.append(nxt)
        ob, ab = ob.roll(-1, dims=1), ab.roll(-1, dims=1)
        ob[:, -1] = nxt
    return torch.stack(frames, 1)


@torch.no_grad()
def score(model, obs0, act0, actions, next_frames):
    """Reward head over a sequence: burn-in on the prompt window, then one transition per decision whose next
    frame is next_frames[:, k]; the window holds the same frames the head is scored on (real or imagined)."""
    S, K = next_frames.shape[:2]
    ob, ab = obs0.expand(S, -1, -1, -1, -1).clone(), act0.expand(S, -1, -1).clone()
    *_, hc = model.predict_rew_end(ob[:, :-1], ab[:, :-1], ob[:, 1:])
    rews = []
    for k in range(K):
        ab[:, -1] = actions[k]
        r, _, hc = model.predict_rew_end(ob[:, -1:], ab[:, -1:], next_frames[:, k].unsqueeze(1), hc)
        rews.append(r.squeeze(1))
        ob, ab = ob.roll(-1, dims=1), ab.roll(-1, dims=1)
        ob[:, -1] = next_frames[:, k]
    return torch.stack(rews, 1)


S = len(args.noise_seeds)
rows, step_rows = [], []
t_start = time.time()
for ref_dir in map(Path, args.refs):
    ref_summary = json.loads((ref_dir / "summary.json").read_text())
    assert ref_summary["task_names"] == task_names, (ref_summary["task_names"], task_names)
    assert {k: ref_summary["pilot_env"][k] for k in ("domain_name", "size", "camera_id", "action_repeat")} == \
        {k: first.env.train[k] for k in ("domain_name", "size", "camera_id", "action_repeat")}
    clips = json.loads((ref_dir / "clips.json").read_text())["clips"]
    for ci, c in enumerate(clips):
        data = np.load(ref_dir / f"seed_{c['seed']}.npz")
        K, t0 = len(c["real_rewards"]), c["t0"]
        frames = to_float(data["frames"][t0 - n_cond + 1:t0 + K + 1]).to(device)   # t0-3 .. t0+K
        acts = torch.as_tensor(data["actions"]).float().to(device)
        true_r = data["rewards"][t0:t0 + K]                                         # (K, tasks)
        assert np.allclose(true_r[:, task_names.index(ref_summary["reference_task"])], c["real_rewards"])
        obs0 = frames[:n_cond].unsqueeze(0)
        act0 = torch.cat([acts[t0 - n_cond + 1:t0], torch.zeros(1, acts.shape[1], device=device)]).unsqueeze(0)
        replay = acts[t0:t0 + K]
        real_next = frames[n_cond:].unsqueeze(0)                                    # (1, K, ...) frames t0+1..t0+K
        noise = torch.stack([torch.randn(K, 3, 64, 64, device=device,
                                         generator=torch.Generator(device=device).manual_seed(1000 * s + 7))
                             for s in args.noise_seeds])
        pred = imagine(obs0, act0, replay, noise)                                   # (S, K, 3, 64, 64)
        mse = ((pred - real_next) ** 2).flatten(2).mean(2).cpu().numpy()            # (S, K)
        clip_id = f"{c['task']}_seed{c['seed']}_{c['phase']}_t{t0}"
        rew_real, rew_imag = {}, {}
        for name, model in rew_models.items():
            rew_real[name] = score(model, obs0, act0, replay, real_next)[0].cpu().numpy()   # (K,)
            rew_imag[name] = score(model, obs0, act0, replay, pred).cpu().numpy()           # (S, K)
        np.savez_compressed(out / "predictions" / f"{clip_id}.npz", pred=to_uint8(pred), mse=mse,
                            noise_seeds=np.array(args.noise_seeds),
                            **{f"rew_real_{n}": v for n, v in rew_real.items()},
                            **{f"rew_imag_{n}": v for n, v in rew_imag.items()})
        for si, s in enumerate(args.noise_seeds):
            for name in rew_models:
                tr = true_r[:, task_names.index(name)]
                rows.append(dict(method=args.method, reference_task=c["task"], seed=c["seed"], phase=c["phase"],
                                 label=c["label"], t0=t0, clip_id=clip_id, noise_seed=s, head=name,
                                 head_is_reference_task=name == ref_summary["reference_task"],
                                 frame_mse_mean=float(mse[si].mean()), frame_mse_k1=float(mse[si, 0]),
                                 frame_mse_k5=float(mse[si, 4]), frame_mse_k10=float(mse[si, -1]),
                                 true_sum=float(tr.sum()), real_pred_sum=float(rew_real[name].sum()),
                                 imag_pred_sum=float(rew_imag[name][si].sum()),
                                 real_mae=float(np.abs(rew_real[name] - tr).mean()),
                                 imag_mae=float(np.abs(rew_imag[name][si] - tr).mean()),
                                 imag_vs_real_pred_mae=float(np.abs(rew_imag[name][si] - rew_real[name]).mean())))
                for k in range(K):
                    step_rows.append(dict(method=args.method, clip_id=clip_id, noise_seed=s, head=name, k=k + 1,
                                          frame_mse=float(mse[si, k]), true_reward=float(tr[k]),
                                          real_pred=float(rew_real[name][k]), imag_pred=float(rew_imag[name][si, k])))
        print(f"{clip_id}: mse k1 {mse[:, 0].mean():.4f} k10 {mse[:, -1].mean():.4f} | " + " | ".join(
            f"{n} true {true_r[:, task_names.index(n)].sum():.2f} real {rew_real[n].sum():.2f} "
            f"imag {rew_imag[n].sum(1).mean():.2f}" for n in rew_models), flush=True)

for name, data in (("clips.csv", rows), ("steps.csv", step_rows)):
    with open(out / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
settings = dict(method=args.method, run=str(run), milestone=str(milestone_path), member_index=member_index,
                member_sha256=member_sha, downstream_pilot=str(pilots[0]), heads=head_files,
                sampler=OmegaConf.to_container(first.world_model_env.diffusion_sampler), n_cond=n_cond,
                noise_seeds=args.noise_seeds, noise_rule="Generator(device).manual_seed(1000*s+7), K draws of (3,64,64)",
                references=[str(Path(r).resolve()) for r in args.refs], task_names=task_names,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), wall_s=time.time() - t_start,
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None, torch=torch.__version__)
(out / "settings.json").write_text(json.dumps(settings, indent=2, default=str))
print("done", json.dumps({k: settings[k] for k in ("member_index", "member_sha256", "sampler")}))
