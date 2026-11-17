"""3-vs-5 denoising-step open-loop rollouts of recorded replay actions on a frozen DIAMOND checkpoint (read-only).

For each 10-decision clip of the real train replay: start from the real frame/action window (as WorldModelEnv builds it
from a replay prompt: 4 frames, 3 previous actions, rew/end LSTM burned in over the window's 3 transitions), feed the
RECORDED actions, and let each sampler condition on its own predicted frames. The two samplers differ only in
num_steps_denoising; at every imagined step both start from the same initial noise (paired noise seeds).

Fall labels come from the real/predicted task reward per agent step (action repeat 2, max 2.0): standing still upright
earns ~0.33, lying down ~0.04. upright: r >= UP; fallen: r < DOWN.

Usage: python denoising_steps_rollout.py --run-root <run> --ckpt <agent_epoch_NNNNN.pt> --out <dir>
       [--steps 3 5] [--noise-seeds 0 1 2] [--per-category 2] [--recent-episodes 60]
"""
import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run-root", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--out", required=True)
p.add_argument("--steps", type=int, nargs=2, default=[3, 5])
p.add_argument("--noise-seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--per-category", type=int, default=2)
p.add_argument("--recent-episodes", type=int, default=60, help="search the latest N train episodes first")
p.add_argument("--length", type=int, default=10)
p.add_argument("--up", type=float, default=0.25)
p.add_argument("--down", type=float, default=0.10)
p.add_argument("--device", default="cuda:0")
args = p.parse_args()

run_root = Path(args.run_root)
sys.path.insert(0, str(run_root / "src"))

import torch  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from agent import Agent  # noqa: E402
from data.episode import Episode  # noqa: E402
from envs.dm_control_env import DMControlEnv  # noqa: E402
from models.diffusion import DiffusionSampler  # noqa: E402
from models.diffusion.diffusion_sampler import build_sigmas  # noqa: E402

out = Path(args.out)
(out / "videos").mkdir(parents=True, exist_ok=True)
device = torch.device(args.device)
K, UP, DOWN = args.length, args.up, args.down

OmegaConf.register_new_resolver("eval", eval)
cfg = OmegaConf.load(run_root / "config" / "trainer.yaml")
OmegaConf.resolve(cfg)
probe = DMControlEnv(**{k: v for k, v in cfg.env.test.items() if k != "type"})
action_kwargs = dict(continuous_action_dim=int(probe.action_dim), action_low=probe.action_low.tolist(),
                     action_high=probe.action_high.tolist())
probe.close()
agent = Agent(instantiate(cfg.agent, **action_kwargs)).to(device)
agent.load(Path(args.ckpt))
agent.eval().requires_grad_(False)
rew_end = agent.rew_end_model
n_cond = cfg.agent.denoiser.inner_model.num_steps_conditioning
base_cfg = instantiate(cfg.world_model_env.diffusion_sampler)
assert base_cfg.order == 1 and base_cfg.s_churn == 0, "paired-noise sampler below assumes Euler without churn"
samplers = {n: DiffusionSampler(agent.denoiser, replace(base_cfg, num_steps_denoising=n)) for n in args.steps}


@torch.no_grad()
def sample_from(sampler, x, prev_obs, prev_act):
    """DiffusionSampler.sample (Euler, s_churn=0) with the initial noise x given instead of drawn."""
    b, t, c, h, w = prev_obs.size()
    prev_obs = prev_obs.reshape(b, t * c, h, w)
    for sigma, next_sigma in zip(sampler.sigmas[:-1], sampler.sigmas[1:]):
        denoised = sampler.denoiser.denoise(x, sigma, prev_obs, prev_act)
        x = x + (x - denoised) / sigma * (next_sigma - sigma)
    return x


# Sanity: the reimplementation reproduces DiffusionSampler.sample bit for bit under the same RNG draw.
_obs = torch.zeros(2, n_cond, 3, 64, 64, device=device)
_act = torch.zeros(2, n_cond, probe.action_dim, device=device)
for n, s in samplers.items():
    torch.manual_seed(0)
    ref, _ = s.sample(_obs, _act)
    torch.manual_seed(0)
    mine = sample_from(s, torch.randn(2, 3, 64, 64, device=device), _obs, _act)
    assert torch.equal(ref, mine), f"sampler reimplementation differs for {n} steps"

# ---- clip selection from the real train replay (read-only) ----
from data.dataset import Dataset  # noqa: E402

train = Dataset(run_root / "dataset" / "train", "train_dataset")  # read-only: only info.pt and episode files are read
train.load_from_default_path()
paths = {i: train._get_episode_path(i) for i in range(train.num_episodes)}
rewards = {i: train.load_episode(i).rew.numpy() for i in paths}
STUMBLE = 0.15


def classify(r):
    """upright: every step >= UP. falls: from some step on every step < DOWN, for >= 3 steps.
    stumble_recover: starts and ends >= UP with a dip below STUMBLE in between."""
    if len(r) < K or r[0] < UP:
        return None
    if (r >= UP).all():
        return "upright"
    below = np.where(r < DOWN)[0]
    if len(below) and (r[below[0]:] < DOWN).all() and len(r) - below[0] >= 3:
        return "falls"
    if r[-1] >= UP and r.min() < STUMBLE:
        return "stumble_recover"
    return None


order = sorted(rewards, reverse=True)
recent, rest = order[:args.recent_episodes], order[args.recent_episodes:]
clips, used = [], set()
for category in ("upright", "stumble_recover", "falls"):
    found = []
    for pool in (recent, rest):
        for i in pool:
            if i in used or len(found) >= args.per_category:
                continue
            r = rewards[i]
            for t0 in range(n_cond - 1, len(r) - K):
                if classify(r[t0:t0 + K]) == category:
                    found.append(dict(category=category, episode=i, start_step=t0, path=str(paths[i]),
                                      real_rewards=r[t0:t0 + K].tolist()))
                    used.add(i)
                    break
        if len(found) >= args.per_category:
            break
    clips += found
(out / "clips.json").write_text(json.dumps(clips, indent=2))
print("clips:", [(c["category"], c["episode"], c["start_step"]) for c in clips], flush=True)


# ---- paired rollouts ----
@torch.no_grad()
def rollout(ep, t0, sampler, noise):
    obs = ep.obs[t0 - n_cond + 1:t0 + 1].unsqueeze(0).to(device)                     # frames t0-3..t0
    act = torch.cat([ep.act[t0 - n_cond + 1:t0], torch.zeros(1, ep.act.shape[1])]).unsqueeze(0).to(device)
    b = noise.shape[0]
    ob, ab = obs.expand(b, -1, -1, -1, -1).clone(), act.expand(b, -1, -1).clone()
    *_, hc = rew_end.predict_rew_end(ob[:, :-1], ab[:, :-1], ob[:, 1:])
    frames, rew, end_p = [], [], []
    for k in range(K):
        ab[:, -1] = ep.act[t0 + k].to(device)
        nxt = sample_from(sampler, noise[:, k], ob, ab) if sampler is not None else \
            ep.obs[t0 + k + 1].to(device).expand(b, -1, -1, -1)                    # None: teacher-forced real frames
        r, logits_end, hc = rew_end.predict_rew_end(ob[:, -1:], ab[:, -1:], nxt.unsqueeze(1), hc)
        rew.append(r.squeeze(1))
        end_p.append(logits_end.softmax(-1)[:, 0, 1])
        frames.append(nxt)
        ob, ab = ob.roll(-1, dims=1), ab.roll(-1, dims=1)
        ob[:, -1] = nxt
    return torch.stack(frames, 1), torch.stack(rew, 1), torch.stack(end_p, 1)


def fall_step(r):
    below = np.where(np.asarray(r) < DOWN)[0]
    return int(below[0]) if len(below) else None


S = len(args.noise_seeds)
rows, steps_rows, video_data = [], [], {}
for ci, c in enumerate(clips):
    ep = Episode.load(Path(c["path"]), map_location="cpu")
    t0 = c["start_step"]
    real_r = ep.rew[t0:t0 + K].numpy()
    real_frames = ep.obs[t0 + 1:t0 + K + 1]
    # Same initial diffusion noise per (noise seed, imagined step) for both samplers; independent of the clip.
    noise = torch.stack([torch.randn(K, 3, 64, 64, device=device, generator=torch.Generator(device=device).manual_seed(
        1000 * s + 7)) for s in args.noise_seeds])
    _, tf_r, _ = rollout(ep, t0, None, noise[:1])
    tf_r = tf_r[0].cpu().numpy()
    preds = {}
    for n, sampler in samplers.items():
        f, r, e = rollout(ep, t0, sampler, noise)
        preds[n] = (f.cpu(), r.cpu().numpy(), e.cpu().numpy())
        for si, s in enumerate(args.noise_seeds):
            mse = ((f[si].cpu() - real_frames) ** 2).flatten(1).mean(1).numpy()
            pf, rf = fall_step(r[si].cpu().numpy()), fall_step(real_r)
            rows.append(dict(clip=ci, category=c["category"], episode=c["episode"], start_step=t0, denoising_steps=n,
                             noise_seed=s, real_fall_step=rf, pred_fall_step=pf,
                             false_fall=pf is not None and rf is None, missed_fall=pf is None and rf is not None,
                             real_cum_reward=float(real_r.sum()), pred_cum_reward=float(r[si].sum().item()),
                             teacher_forced_cum_reward=float(tf_r.sum()),
                             cum_reward_error=float(r[si].sum().item() - real_r.sum()),
                             reward_mae=float(np.abs(r[si].cpu().numpy() - real_r).mean()),
                             frame_mse_mean=float(mse.mean()), frame_mse_last=float(mse[-1]),
                             end_prob_max=float(e[si].max().item())))
            for k in range(K):
                steps_rows.append(dict(clip=ci, category=c["category"], denoising_steps=n, noise_seed=s, step=k,
                                       real_reward=float(real_r[k]), pred_reward=float(r[si, k].item()),
                                       teacher_forced_reward=float(tf_r[k]), end_prob=float(e[si, k].item()),
                                       frame_mse=float(mse[k])))
    video_data[ci] = (ep.obs[t0:t0 + K + 1], real_r, preds, ep.obs[t0])
    print(f"clip {ci} {c['category']:15s} ep {c['episode']} t0 {t0}: real cum {real_r.sum():.2f} | " +
          " | ".join(f"{n}-step cum " + ",".join(f"{x:.2f}" for x in preds[n][1].sum(1)) for n in samplers), flush=True)

for name, data in (("rollouts.csv", rows), ("per_step_rewards.csv", steps_rows)):
    with open(out / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

# ---- side-by-side videos: rows = noise seeds, columns = real | 3-step | 5-step ----
try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None
if Image is not None:
    def to_img(x, scale=3):
        a = ((x.clamp(-1, 1) + 1) / 2 * 255).round().byte().permute(1, 2, 0).numpy()
        return Image.fromarray(a).resize((64 * scale, 64 * scale), Image.NEAREST)
    for ci, (real_seq, real_r, preds, first) in video_data.items():
        frames = []
        for k in range(K + 1):
            tile, pad, head = 192, 4, 28
            cols = 1 + len(preds)
            canvas = Image.new("RGB", (cols * (tile + pad), head + S * (tile + pad + 14)), "white")
            d = ImageDraw.Draw(canvas)
            labels = ["real"] + [f"{n}-step" for n in preds]
            for j, lab in enumerate(labels):
                d.text((j * (tile + pad) + 4, 4), f"{lab}  t={k}", fill="black")
            for si in range(S):
                y = head + si * (tile + pad + 14)
                imgs = [real_seq[k]] + [first if k == 0 else preds[n][0][si, k - 1] for n in preds]
                txt = [f"r={real_r[k - 1]:.2f}" if k else "start"] + \
                      [f"r={preds[n][1][si, k - 1]:.2f}" if k else f"seed {args.noise_seeds[si]}" for n in preds]
                for j, (im, tx) in enumerate(zip(imgs, txt)):
                    canvas.paste(to_img(im), (j * (tile + pad), y))
                    d.text((j * (tile + pad) + 4, y + tile), tx, fill="black")
            frames.append(canvas)
        c = clips[ci]
        frames[0].save(out / "videos" / f"clip{ci}_{c['category']}_ep{c['episode']}_t{c['start_step']}.gif",
                       save_all=True, append_images=frames[1:], duration=400, loop=0)

# ---- summary ----
summary = {}
for n in args.steps:
    rs = [r for r in rows if r["denoising_steps"] == n]
    summary[n] = dict(false_falls=sum(r["false_fall"] for r in rs), missed_falls=sum(r["missed_fall"] for r in rs),
                      rollouts=len(rs), cum_reward_abs_error=float(np.mean([abs(r["cum_reward_error"]) for r in rs])),
                      reward_mae=float(np.mean([r["reward_mae"] for r in rs])),
                      frame_mse=float(np.mean([r["frame_mse_mean"] for r in rs])))
paired = []
for ci in range(len(clips)):
    for s in args.noise_seeds:
        a, b = [next(r for r in rows if r["clip"] == ci and r["noise_seed"] == s and r["denoising_steps"] == n)
                for n in args.steps]
        paired.append(abs(b["cum_reward_error"]) < abs(a["cum_reward_error"]))
summary["paired_cum_error_lower_with_more_steps"] = f"{sum(paired)}/{len(paired)}"
summary["thresholds"] = dict(upright=UP, fallen=DOWN, stumble_dip=STUMBLE, length=K)
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print("weights untouched (eval, no_grad); replay read-only")
