"""Whole-episode open-loop video of a frozen 100k world model driven by a TD-MPC2 reference action sequence.

Same models as wm_fidelity.py (downstream pilot's denoiser member, sampler and reward heads; files read in place).
For each reference episode: history = real frames 0..3 and actions 0..2; then all remaining recorded actions 3..T-1
are replayed open loop and the model conditions only on its own predicted frames (T-3 imagined frames). Every
reward head scores the imagined sequence and, for comparison, the real one (burn-in on the 3 real history
transitions). Initial noise: torch.Generator(device).manual_seed(1000 * s + 7), one (3, 64, 64) draw per step,
identical for every method.

Usage: python wm_episode.py --rf-src <rf>/src --method lcg --run <rf>/outputs/lcg/walker/seed_0            --refs <ref>/walker-stand ... --out <dir> [--seeds 1001] [--noise-seeds 0]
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
p.add_argument("--noise-seeds", type=int, nargs="+", default=[0])
p.add_argument("--seeds", type=int, nargs="+", default=[1001])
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
(out / "episodes").mkdir(parents=True, exist_ok=True)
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
def run_episode(frames, acts, noise):
    """frames (T+1, 3, 64, 64) real, acts (T, A); returns imagined frames (S, T-3, ...) and per-head rewards."""
    S, T = noise.shape[0], acts.shape[0]
    obs0 = frames[:n_cond].unsqueeze(0)
    act0 = torch.cat([acts[:n_cond - 1], torch.zeros(1, acts.shape[1], device=device)]).unsqueeze(0)
    ob, ab = obs0.expand(S, -1, -1, -1, -1).clone(), act0.expand(S, -1, -1).clone()
    rob, rab = obs0.clone(), act0.clone()
    hc_i, hc_r = {}, {}
    for name, m in rew_models.items():
        *_, hc_i[name] = m.predict_rew_end(ob[:, :-1], ab[:, :-1], ob[:, 1:])
        *_, hc_r[name] = m.predict_rew_end(rob[:, :-1], rab[:, :-1], rob[:, 1:])
    pred, r_imag, r_real = [], {n: [] for n in rew_models}, {n: [] for n in rew_models}
    for i, t in enumerate(range(n_cond - 1, T)):
        ab[:, -1] = acts[t]
        rab[:, -1] = acts[t]
        nxt, _ = sampler.sample(ob, ab, noise=noise[:, i])
        real_nxt = frames[t + 1].unsqueeze(0)
        for name, m in rew_models.items():
            r, _, hc_i[name] = m.predict_rew_end(ob[:, -1:], ab[:, -1:], nxt.unsqueeze(1), hc_i[name])
            r_imag[name].append(r.squeeze(1))
            r, _, hc_r[name] = m.predict_rew_end(rob[:, -1:], rab[:, -1:], real_nxt.unsqueeze(1), hc_r[name])
            r_real[name].append(r.squeeze(1))
        pred.append(to_uint8(nxt.unsqueeze(1))[:, 0])
        ob, ab = ob.roll(-1, dims=1), ab.roll(-1, dims=1)
        ob[:, -1] = nxt
        rob, rab = rob.roll(-1, dims=1), rab.roll(-1, dims=1)
        rob[:, -1] = real_nxt
    return (np.stack(pred, 1), {n: torch.stack(v, 1).cpu().numpy() for n, v in r_imag.items()},
            {n: torch.stack(v, 1)[0].cpu().numpy() for n, v in r_real.items()})


t_start = time.time()
summary = []
for ref_dir in map(Path, args.refs):
    ref_summary = json.loads((ref_dir / "summary.json").read_text())
    assert ref_summary["task_names"] == task_names, (ref_summary["task_names"], task_names)
    for seed in args.seeds:
        data = np.load(ref_dir / f"seed_{seed}.npz")
        frames = to_float(data["frames"]).to(device)
        acts = torch.as_tensor(data["actions"]).float().to(device)
        T = acts.shape[0]
        noise = torch.stack([torch.randn(T - n_cond + 1, 3, 64, 64, device=device,
                                         generator=torch.Generator(device=device).manual_seed(1000 * s + 7))
                             for s in args.noise_seeds])
        pred, r_imag, r_real = run_episode(frames, acts, noise)
        true_r = data["rewards"][n_cond - 1:]
        name = f"{ref_summary['task']}_seed{seed}"
        np.savez_compressed(out / "episodes" / f"{name}.npz", pred=pred, first_step=n_cond - 1,
                            noise_seeds=np.array(args.noise_seeds),
                            **{f"rew_imag_{n}": v for n, v in r_imag.items()},
                            **{f"rew_real_{n}": v for n, v in r_real.items()})
        mse = ((torch.as_tensor(pred[0]).float() / 255 * 2 - 1).permute(0, 3, 1, 2) -
               frames[n_cond:].cpu()).pow(2).flatten(1).mean(1).numpy()
        h = ref_summary["reference_task"]
        row = dict(task=ref_summary["task"], seed=seed, steps=int(pred.shape[1]),
                   true_return=float(true_r[:, task_names.index(h)].sum()),
                   head_on_real=float(r_real[h].sum()), head_on_imagined=float(r_imag[h][0].sum()),
                   mse_first10=float(mse[:10].mean()), mse_last100=float(mse[-100:].mean()))
        summary.append(row)
        print(json.dumps(row), flush=True)
settings = dict(method=args.method, run=str(run), milestone=str(milestone_path), member_index=member_index,
                member_sha256=member_sha, heads=head_files,
                sampler=OmegaConf.to_container(first.world_model_env.diffusion_sampler), n_cond=n_cond,
                seeds=args.seeds, noise_seeds=args.noise_seeds,
                noise_rule="Generator(device).manual_seed(1000*s+7), one (3,64,64) draw per imagined step",
                references=[str(Path(r).resolve()) for r in args.refs], episodes=summary,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), wall_s=time.time() - t_start)
(out / "settings.json").write_text(json.dumps(settings, indent=2, default=str))
