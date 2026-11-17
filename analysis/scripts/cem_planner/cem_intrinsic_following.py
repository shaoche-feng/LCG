"""Matched-start intrinsic-reward following test on a frozen exploration milestone (evaluation only).

Sibling of cem_planner_eval.py (which plans with a task-reward DIAMOND + PMPO training checkpoint): here the
world model and the intrinsic scorer are the milestone's frozen denoiser(s) and scorer files, restored with
LCG-reward-free-experiment's exploration_analysis.restore_milestone_scorer (manifest checksums checked), and
the planner ranks imagined action sequences by cumulative intrinsic reward. Nothing is trained or refitted;
the milestone is only read (every file's sha256 is compared before and after).

Controllers, each run from the same fresh DM Control resets (one episode per reset seed, the run's
env.train settings, `--decisions` real decisions):
  cem      CEM-only: mean = midpoint of the action bounds, std = --cem-init-std x half-width; --iters
           iterations of --candidates sequences of length --horizon, refit on the --elites best (elite mean,
           population std); the best-scoring sequence over all iterations gives its first action only; replan
           from the next real observation. Score = sum_k r_k (undiscounted) of the method's policy reward
           (the scorer's frozen scale of the raw score; every method's scale is linear, so the ranking is that
           of the raw sum). No actor proposals, no terminal critic.
  pmpo     the milestone's saved PMPO actor (exploration_policy.pt), sampling as the collector does
           (stochastic, no epsilon), from the real 4-frame history.
  uniform  actions uniform within the bounds (the Uniform collector's rule).

Imagined steps follow WorldModelEnv: window = real frames t-n+1..t (zero padding before the episode start) and
actions t-n+1..t-1 with the candidate action in the last slot.
  full ensemble / Laplace: members predict from shared initial noise (num_noise_samples draws); the raw score
                           is their disagreement (mean over draws); the next frame is a uniformly drawn
                           member's prediction from the first draw.
  LCG:                     next frame from the denoiser; raw = the frozen round's score of (window, frame).
  Plan2Explore:            raw = head disagreement on the feature of the current frame (context one frame
                           further back) and the action; next frame from the denoiser.

Real transitions of every controller are then scored with the same FrozenScorer.score call as the
follow-intrinsic-reward test (exploration_analysis.py), with one --scoring-seed for all controllers and seeds:
transition j of every episode gets the same draws.

Usage:
  python cem_intrinsic_following.py --rf-src <LCG-reward-free-experiment>/src --method lcg \
      --milestone <run>/milestones/steps_050000 --out <new dir> [--controllers cem,pmpo,uniform] \
      [--seeds 1001 1002 1003 1004] [--decisions 50] [--horizon 15 --candidates 32 --iters 2 --elites 8]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--rf-src", required=True, help="LCG-reward-free-experiment/src (exploration_analysis and models)")
p.add_argument("--method", required=True, choices=["lcg", "laplace-ensemble", "full-ensemble", "plan2explore"])
p.add_argument("--milestone", required=True)
p.add_argument("--out", required=True)
p.add_argument("--controllers", default="cem,pmpo,uniform")
p.add_argument("--seeds", type=int, nargs="+", default=[1001, 1002, 1003, 1004])
p.add_argument("--decisions", type=int, default=50)
p.add_argument("--horizon", type=int, default=15)
p.add_argument("--candidates", type=int, default=32)
p.add_argument("--iters", type=int, default=2)
p.add_argument("--elites", type=int, default=8)
p.add_argument("--cem-init-std", type=float, default=1.0, help="initial std as a fraction of the half-width")
p.add_argument("--scoring-seed", type=int, default=0)
p.add_argument("--device", default="cuda:0")
args = p.parse_args()

sys.path.insert(0, str(Path(args.rf_src).resolve()))
import torch  # noqa: E402
from hydra.utils import instantiate  # noqa: E402

import exploration_analysis as ea  # noqa: E402
from coroutines.frame_history import FrameHistory  # noqa: E402
from envs.dm_control_env import DMControlEnv  # noqa: E402
from envs.world_model_env import ensemble_disagreement  # noqa: E402
from intrinsic_reward.intrinsic_eval import preserved  # noqa: E402
from models.pmpo_beta import PMPOBeta  # noqa: E402

milestone_path = Path(args.milestone).resolve()
out = Path(args.out)
if out.exists() and any(out.iterdir()):
    raise SystemExit(f"{out} exists and is not empty: results go to a new directory")
out.mkdir(parents=True, exist_ok=True)
device = torch.device(args.device)
if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True  # as during exploration training


def file_hashes(root: Path):
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob("*")) if f.is_file()}


hashes_before = file_hashes(milestone_path)

# ---------------------------------------------------------------- frozen world model, scorer, actor
t_load = time.time()
scorer, milestone, cfg = ea.restore_milestone_scorer(args.method, milestone_path, device)
manifest = milestone.manifest
env_kwargs = {k: v for k, v in dict(cfg.env.train).items() if k != "type"}
env_kwargs["task_names"] = list(env_kwargs["task_names"])
probe = DMControlEnv(**env_kwargs)
low = torch.as_tensor(probe.action_low, device=device)
high = torch.as_tensor(probe.action_high, device=device)
probe.close()
mid, half = (low + high) / 2, (high - low) / 2
A, H, n = low.numel(), args.horizon, scorer.n

ac_cfg = instantiate(cfg.agent.actor_critic)
ac_cfg.continuous_action_dim, ac_cfg.action_low, ac_cfg.action_high = A, low.tolist(), high.tolist()
actor = PMPOBeta(ac_cfg).to(device)
actor.load_state_dict(torch.load(milestone_path / "exploration_policy.pt", map_location="cpu", weights_only=False))
actor.eval().requires_grad_(False)
for d in scorer.denoisers:
    d.eval().requires_grad_(False)
sampler0 = scorer.samplers[0]
load_seconds = time.time() - t_load


@torch.no_grad()
def imagined_step(obs_buf, act_buf, prev_obs, prev_act):
    """Raw intrinsic score of each row's transition (window, last action) and the imagined next frame."""
    N, _, c, h, w = obs_buf.shape
    if args.method in ("full-ensemble", "laplace-ensemble"):
        scores, first = [], None
        for s in range(scorer.noise_samples):
            noise = torch.randn(N, c, h, w, device=device)
            if scorer.laplace is not None:
                with preserved(scorer.laplace, ("prediction_seconds", "prediction_calls", "prefix_evaluations")):
                    predictions = scorer.laplace.predict_members(sampler0, obs_buf, act_buf, noise)
            else:
                predictions = torch.stack([sm.sample(obs_buf, act_buf, noise)[0] for sm in scorer.samplers])
            scores.append(ensemble_disagreement(predictions))
            if s == 0:
                first = predictions
        member = torch.randint(first.shape[0], (N,), device=device)
        return torch.stack(scores).mean(0), first[member, torch.arange(N, device=device)]
    if args.method == "plan2explore":
        p2e = scorer.plan2explore
        context = torch.cat((prev_obs.unsqueeze(1), obs_buf[:, :-1]), dim=1)
        context_act = torch.cat((prev_act.unsqueeze(1), act_buf[:, :-1]), dim=1)
        with preserved(p2e.extractor, ("seconds",)):
            features = p2e.extractor(obs_buf[:, -1], context, context_act)
        raw = p2e.disagreement(features, act_buf[:, -1])
        return raw, sampler0.sample(obs_buf, act_buf)[0]
    nxt = sampler0.sample(obs_buf, act_buf)[0]  # LCG
    candidates = [(obs_buf[j:j + 1].reshape(1, -1, h, w), act_buf[j:j + 1], nxt[j:j + 1]) for j in range(N)]
    return scorer.lcg.score_candidates(candidates).float(), nxt


def policy_reward(raw):
    scaled = scorer.scale(raw)
    return (raw if scaled is None else scaled).float().to(device)


def real_context(frames, actions):
    """(obs (1,n,c,h,w), act (1,n,A) with a free last slot, frame and action before the window)."""
    t = len(frames) - 1
    zero_obs, zero_act = torch.zeros_like(frames[0]), torch.zeros(A, device=device)
    get_f = lambda i: frames[i] if i >= 0 else zero_obs
    get_a = lambda i: actions[i] if 0 <= i < t else zero_act
    obs = torch.stack([get_f(i) for i in range(t - n + 1, t + 1)]).unsqueeze(0)
    act = torch.stack([get_a(i) for i in range(t - n + 1, t + 1)]).unsqueeze(0)
    return obs, act, get_f(t - n).unsqueeze(0), get_a(t - n).unsqueeze(0)


@torch.no_grad()
def rollout_scores(ctx, actions):
    """Cumulative policy reward of open-loop sequences actions (N, H, A) from copies of the real start."""
    obs0, act0, prev_obs0, prev_act0 = ctx
    N = actions.shape[0]
    ob, ab = obs0.expand(N, -1, -1, -1, -1).clone(), act0.expand(N, -1, -1).clone()
    po, pa = prev_obs0.expand(N, -1, -1, -1).clone(), prev_act0.expand(N, -1).clone()
    total = torch.zeros(N, device=device)
    for k in range(H):
        ab[:, -1] = actions[:, k]
        raw, nxt = imagined_step(ob, ab, po, pa)
        total += policy_reward(raw)
        po, pa = ob[:, 0].clone(), ab[:, 0].clone()
        ob, ab = ob.roll(-1, dims=1), ab.roll(-1, dims=1)
        ob[:, -1] = nxt
    return total


@torch.no_grad()
def plan(ctx):
    mean, std = mid.expand(H, A).clone(), (args.cem_init_std * half).expand(H, A).clone()
    best_score, best_seq, rec = -float("inf"), None, {}
    for it in range(args.iters):
        samples = (mean + std * torch.randn(args.candidates, H, A, device=device)).clamp(low, high)
        scores = rollout_scores(ctx, samples)
        top = scores.topk(args.elites).indices
        elites = samples[top]
        if scores[top[0]] > best_score:
            best_score, best_seq, rec["best_iter"] = scores[top[0]].item(), samples[top[0]], it
        rec[f"iter{it}_score_mean"], rec[f"iter{it}_score_max"] = scores.mean().item(), scores.max().item()
        mean, std = elites.mean(0), elites.std(0, unbiased=False)
    rec["best_score"] = best_score
    return best_seq[0], rec


def observation(image):
    return torch.as_tensor(image.copy(), device=device).float().div(255).mul(2).sub(1).permute(2, 0, 1)


def run_episode(controller, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = DMControlEnv(**env_kwargs, seed=seed)
    image, _ = env.reset(seed=seed)
    frames = [observation(image)]
    history = FrameHistory(frames[0].unsqueeze(0), actor.frame_stack)
    actions, task_rewards, latency, records = [], [], [], []
    ended = False
    try:
        for step in range(args.decisions):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                if controller == "cem":
                    action, rec = plan(real_context(frames, actions))
                elif controller == "pmpo":
                    raw, _ = actor.predict_act_value(history.state)
                    action, rec = actor.sample_action(raw)[0], {}
                else:
                    action, rec = low + torch.rand(A, device=device) * (high - low), {}
            a_np = action.cpu().numpy()
            latency.append(time.perf_counter() - t0)
            records.append(rec)
            image, _, end, trunc, info = env.step(a_np)
            task_rewards.append(info["task_rewards"].tolist())
            actions.append(action.float())
            frames.append(observation(image))
            history.advance(frames[-1].unsqueeze(0), torch.tensor([False], device=device))
            if end or trunc:
                ended = True
                break
    finally:
        env.close()
    return frames, actions, dict(controller=controller, seed=seed, decisions=len(actions), ended_early=ended,
                                 task_names=env_kwargs["task_names"], task_rewards=task_rewards,
                                 actions=[a.tolist() for a in actions], latency_s=latency,
                                 seconds_per_decision=float(np.mean(latency)),
                                 latency_median_s=float(np.median(latency)), plan_records=records or None)


def real_batch(frames, actions):
    """window_batch's fields for the episode's real transitions (every one has its real successor)."""
    from intrinsic_reward.intrinsic_eval import sampler_windows
    from intrinsic_reward.plan2explore import context_window
    obs = torch.stack(frames[:-1]).cpu()
    act = torch.stack(actions).cpu()
    rows = ea._Rows(obs, act, frames[-1].cpu())
    obs_w, act_w, nexts = sampler_windows(rows, n)
    ctx = [context_window(obs, act, i, n) for i in range(len(rows))]
    return dict(obs=obs_w, act=act_w, frame=obs, action=act, context=torch.stack([c[0] for c in ctx]),
                context_act=torch.stack([c[1] for c in ctx]), successor=list(nexts))


settings = dict(
    method=args.method, milestone=str(milestone_path), domain=manifest["domain"], milestone_name=milestone_path.name,
    collected_steps=manifest.get("collected_steps"), epoch=manifest.get("epoch"), env=env_kwargs,
    controllers=args.controllers.split(","), seeds=args.seeds, decisions=args.decisions, scoring_seed=args.scoring_seed,
    planner=dict(horizon=H, candidates=args.candidates, iters=args.iters, elites=args.elites,
                 init_mean="midpoint of action bounds", init_std_fraction_of_half_width=args.cem_init_std,
                 refit="elite mean and population std (no floor)", selection="best-scoring candidate over all iterations",
                 score="sum_k r_k (undiscounted) of the frozen policy reward of the imagined transitions",
                 actor_proposals=False, terminal_critic=False, executed="first action, replan from the next real obs"),
    pmpo=dict(rule="stochastic sample, no epsilon", actor_objective=getattr(actor.cfg, "actor_objective", None),
              actor_distribution=actor.cfg.actor_distribution),
    scorer=scorer.describe(), conditioning_frames=n, device=str(device),
    gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None, torch=torch.__version__,
    load_seconds=load_seconds, rf_src=str(Path(args.rf_src).resolve()), script=str(Path(__file__).resolve()),
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), argv=sys.argv,
)
(out / "settings.json").write_text(json.dumps(settings, indent=2, default=str))
print(json.dumps({k: settings[k] for k in ("method", "domain", "milestone_name", "scorer", "pmpo")}, default=str),
      flush=True)

rows = []
for controller in settings["controllers"]:
    for seed in args.seeds:
        t0 = time.time()
        frames, actions, ep = run_episode(controller, seed)
        raw, scaled = scorer.score(real_batch(frames, actions), args.scoring_seed)
        ok = ~torch.isnan(raw)
        ep.update(raw=[None if not k else float(v) for v, k in zip(raw, ok)],
                  scaled=None if scaled is None else [None if not k else float(v) for v, k in zip(scaled, ok)],
                  scored=int(ok.sum()), raw_mean=float(raw[ok].mean()),
                  scaled_mean=None if scaled is None else float(scaled[ok].mean()), wall_s=time.time() - t0)
        (out / f"episode_{controller}_{seed}.json").write_text(json.dumps(ep))
        rows.append({k: ep[k] for k in ("controller", "seed", "decisions", "scored", "raw_mean", "scaled_mean",
                                        "seconds_per_decision", "wall_s")})
        print(f"{controller:7s} seed {seed}: raw {ep['raw_mean']:.6g} scaled {ep['scaled_mean']} "
              f"scored {ep['scored']}/{ep['decisions']} {ep['seconds_per_decision']:.3f} s/decision "
              f"wall {ep['wall_s']:.0f}s", flush=True)

hashes_after = file_hashes(milestone_path)
summary = dict(settings=settings, episodes=rows, milestone_unchanged=hashes_after == hashes_before,
               milestone_files=len(hashes_before))
by = {(r["controller"], r["seed"]): r for r in rows}
if all(("cem", s) in by and ("pmpo", s) in by for s in args.seeds):
    summary["cem_minus_pmpo_raw"] = {s: by["cem", s]["raw_mean"] - by["pmpo", s]["raw_mean"] for s in args.seeds}
(out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
print("milestone unchanged:", summary["milestone_unchanged"], flush=True)
