"""Evaluation-only comparison of actor-only, CEM-only and actor-guided CEM on a frozen DIAMOND + PMPO checkpoint.

Imports the run's own copied src/ read-only; writes only under --out. No model weights change (checked by checksum).

World-model state at real decision t (as WorldModelEnv builds it from a replay prompt):
  obs window   = real frames t-3..t, zero-padded before the episode start (replay pads with zeros, mask ignored);
  act window   = real actions t-3..t-1 (zero-padded), last slot overwritten by the candidate action;
  rew/end LSTM = burn-in over the window's 3 transitions (obs[:-1], act[:-1] -> obs[1:]), as make_generator_init does.
Actor/critic state = the real 4-frame FrameHistory, advanced with imagined frames inside rollouts.
Score of an action sequence a_0..a_{H-1}: sum_k gamma^k r_k (rewards after a sampled end are dropped);
actor-guided CEM adds gamma^H V(s_H) for rows that did not end (the lambda-return bootstrap convention).

Usage:
  python cem_planner_eval.py --run-root <run> --ckpt <agent_epoch_NNNNN.pt> --out <dir> --arms actor,cem,guided
         [--seeds 1001 1002 1003 1004] [--max-decisions N] [--horizon 10 --candidates 32 --iters 2 --elites 8]
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run-root", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--diag-ckpt", default=None, help="pmpo_diagnostic full snapshot to cross-check weights against")
p.add_argument("--out", required=True)
p.add_argument("--arms", default="actor,cem,guided")
p.add_argument("--seeds", type=int, nargs="+", default=[1001, 1002, 1003, 1004])
p.add_argument("--max-decisions", type=int, default=None, help="smoke test: stop each episode after N decisions")
p.add_argument("--horizon", type=int, default=10)
p.add_argument("--candidates", type=int, default=32)
p.add_argument("--iters", type=int, default=2)
p.add_argument("--elites", type=int, default=8)
p.add_argument("--cem-init-std", type=float, default=1.0, help="CEM-only initial std, as a fraction of the half-width")
p.add_argument("--guided-init-std", type=float, default=0.3, help="actor-guided initial std, fraction of half-width")
p.add_argument("--existing-evaluator", action="store_true", help="also run PMPORunDiagnostic.evaluate()")
p.add_argument("--device", default="cuda:0")
args = p.parse_args()

run_root = Path(args.run_root)
sys.path.insert(0, str(run_root / "src"))  # the code that trained this checkpoint

import torch  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch.distributions.categorical import Categorical  # noqa: E402

from agent import Agent  # noqa: E402
from coroutines.frame_history import FrameHistory  # noqa: E402
from envs.dm_control_env import DMControlEnv  # noqa: E402
from models.diffusion import DiffusionSampler  # noqa: E402
from pmpo_diagnostic import PMPORunDiagnostic, normalize_pixels  # noqa: E402

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
device = torch.device(args.device)

OmegaConf.register_new_resolver("eval", eval)
cfg = OmegaConf.load(run_root / "config" / "trainer.yaml")
OmegaConf.resolve(cfg)
env_kwargs = {k: v for k, v in cfg.env.test.items() if k != "type"}
probe = DMControlEnv(**env_kwargs)
action_kwargs = dict(continuous_action_dim=int(probe.action_dim), action_low=probe.action_low.tolist(),
                     action_high=probe.action_high.tolist())
probe.close()

agent = Agent(instantiate(cfg.agent, **action_kwargs)).to(device)
agent.load(Path(args.ckpt))
agent.eval().requires_grad_(False)
ac, rew_end = agent.actor_critic, agent.rew_end_model
sampler = DiffusionSampler(agent.denoiser, instantiate(cfg.world_model_env.diffusion_sampler))
gamma = float(ac.cfg.gamma)
low, high = ac.action_low, ac.action_high
mid, half = (low + high) / 2, (high - low) / 2
A, H = low.numel(), args.horizon


def checksum():
    h = hashlib.sha256()
    for k, v in agent.state_dict().items():
        if not torch.is_tensor(v):  # PMPOBeta _extra_state (RNG dict), not weights
            continue
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


checksum_before = checksum()
weights_check = None
if args.diag_ckpt:
    snap = torch.load(args.diag_ckpt, map_location="cpu", weights_only=False)["trainer_state"]["agent"]
    own = {k: v for k, v in agent.state_dict().items() if torch.is_tensor(v)}
    diffs = [k for k in own if k not in snap or not torch.equal(own[k].cpu(), snap[k].cpu())]
    weights_check = dict(diag_ckpt=args.diag_ckpt, keys=len(own), mismatched=diffs[:20], n_mismatched=len(diffs))

settings = dict(
    run_root=str(run_root), ckpt=args.ckpt, task=f"{cfg.env.test.domain_name}-{cfg.env.test.task_name}",
    seed=cfg.common.seed, env_test=OmegaConf.to_container(cfg.env.test),
    actor_distribution=ac.cfg.actor_distribution, gamma=gamma, lambda_=ac.cfg.lambda_,
    training_imagination_horizon=ac.cfg.imagination_horizon, world_model_env_horizon=cfg.world_model_env.horizon,
    slow_critic_coef=ac.cfg.slow_critic_coef, entropy_coef=ac.cfg.entropy_coef,
    diffusion_sampler=OmegaConf.to_container(cfg.world_model_env.diffusion_sampler),
    num_steps_conditioning=cfg.agent.denoiser.inner_model.num_steps_conditioning,
    action_low=low.tolist(), action_high=high.tolist(), updates=int(ac.updates.item()),
    planner=dict(horizon=H, candidates=args.candidates, iters=args.iters, elites=args.elites,
                 cem_init_mean="midpoint of action bounds", cem_init_std_fraction_of_half_width=args.cem_init_std,
                 guided_init_mean="deterministic actor rollout in DIAMOND",
                 guided_init_std_fraction_of_half_width=args.guided_init_std,
                 guided_includes_actor_sequence="candidate 0 of iteration 1",
                 refit="elite mean and population std (no floor)", selection="best-scoring candidate over all iterations",
                 score_cem="sum_k gamma^k r_k", score_guided="sum_k gamma^k r_k + gamma^H V(s_H), online critic",
                 end_handling="end ~ Categorical(rew_end logits) as in WorldModelEnv; later rewards and bootstrap masked",
                 executed="first action, replan from the next real observation"),
    seeds=args.seeds, max_decisions=args.max_decisions, device=str(device),
    torch=torch.__version__, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    weights_checksum_before=checksum_before, weights_check=weights_check,
)
(out / "settings.json").write_text(json.dumps(settings, indent=2))
print(json.dumps({k: settings[k] for k in ("task", "seed", "actor_distribution", "gamma", "world_model_env_horizon",
                                           "slow_critic_coef", "updates", "weights_check")}, indent=1), flush=True)


def observation(image):
    return normalize_pixels(torch.as_tensor(image.copy(), device=device).permute(2, 0, 1)).unsqueeze(0)


@torch.no_grad()
def world_model_context(frames, actions):
    """frames: real obs tensors (c,h,w) f_0..f_t; actions: real actions a_0..a_{t-1}. Returns batch-1 buffers."""
    t, n = len(frames) - 1, cfg.agent.denoiser.inner_model.num_steps_conditioning
    zero_obs, zero_act = torch.zeros_like(frames[0]), torch.zeros(A, device=device)
    obs = torch.stack([frames[i] if i >= 0 else zero_obs for i in range(t - n + 1, t + 1)]).unsqueeze(0)
    act = torch.stack([actions[i] if 0 <= i < t else zero_act for i in range(t - n + 1, t + 1)]).unsqueeze(0)
    *_, (hx, cx) = rew_end.predict_rew_end(obs[:, :-1], act[:, :-1], obs[:, 1:])
    return obs, act, hx, cx


@torch.no_grad()
def rollout(ctx, policy_state, actions=None, with_value=False, n=None):
    """Independent copies of the start state per row. actions (N,H,A) open loop, or None: deterministic actor."""
    obs0, act0, hx0, cx0 = ctx
    n = actions.shape[0] if actions is not None else n
    ob, ab = obs0.expand(n, -1, -1, -1, -1).clone(), act0.expand(n, -1, -1).clone()
    hc = (hx0.expand(-1, n, -1).contiguous().clone(), cx0.expand(-1, n, -1).contiguous().clone())
    state = policy_state.expand(n, -1, -1, -1).clone()
    channels = obs0.shape[2]
    score, alive, taken = torch.zeros(n, device=device), torch.ones(n, device=device), []
    for k in range(H):
        a = actions[:, k] if actions is not None else ac.sample_action(ac.actor(state), deterministic=True)
        taken.append(a)
        ab[:, -1] = a
        nxt, _ = sampler.sample(ob, ab)
        r, logits_end, hc = rew_end.predict_rew_end(ob[:, -1:], ab[:, -1:], nxt.unsqueeze(1), hc)
        end = Categorical(logits=logits_end).sample().squeeze(1)
        score += alive * gamma ** k * r.squeeze(1)
        alive = alive * (1 - end.float())
        ob, ab = ob.roll(-1, dims=1), ab.roll(-1, dims=1)
        ob[:, -1] = nxt
        state = torch.cat((state[:, channels:], nxt), dim=1)
    terminal = ac.value(state).squeeze(-1)
    if with_value:
        score += alive * gamma ** H * terminal
    return score, torch.stack(taken, dim=1), terminal


@torch.no_grad()
def plan(ctx, policy_state, guided):
    rec = {}
    if guided:
        _, actor_seq, _ = rollout(ctx, policy_state, n=1)
        mean, std = actor_seq[0].clone(), (args.guided_init_std * half).expand(H, A).clone()
    else:
        mean, std = mid.expand(H, A).clone(), (args.cem_init_std * half).expand(H, A).clone()
    best_score, best_seq = -math.inf, None
    for it in range(args.iters):
        samples = (mean + std * torch.randn(args.candidates, H, A, device=device)).clamp(low, high)
        if guided and it == 0:
            samples[0] = actor_seq[0]
        scores, _, _ = rollout(ctx, policy_state, samples, with_value=guided)
        top = scores.topk(args.elites).indices
        elites = samples[top]
        if scores[top[0]] > best_score:
            best_score, best_seq = scores[top[0]].item(), samples[top[0]]
            rec["best_iter"], rec["best_is_actor_seq"] = it, bool(guided and it == 0 and top[0].item() == 0)
        if guided and it == 0:
            rec["actor_seq_score"] = scores[0].item()
            rec["actor_seq_rank"] = int((scores > scores[0]).sum().item())
        rec[f"iter{it}_score_mean"], rec[f"iter{it}_score_max"] = scores.mean().item(), scores.max().item()
        mean, std = elites.mean(0), elites.std(0, unbiased=False)
    rec["best_score"] = best_score
    return best_seq[0:1], rec


def run_episode(arm, seed):
    torch.manual_seed(seed)
    env = DMControlEnv(**env_kwargs, seed=seed)
    image, _ = env.reset(seed=seed)
    obs = observation(image)
    history = FrameHistory(obs, ac.frame_stack)
    frames, actions, rewards, latency, records = [obs[0]], [], [], [], []
    # Read-only locomotion state after each real step, where the task's physics exposes it (dm_control walker).
    physics = env._dm_env.physics
    probes = {name: getattr(physics, fn) for name, fn in
              (("torso_height", "torso_height"), ("torso_upright", "torso_upright"), ("speed", "horizontal_velocity"))
              if hasattr(physics, fn)}
    locomotion = {name: [] for name in probes}
    try:
        for step in range(10000):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                if arm == "actor":
                    action, rec = ac.sample_action(ac.actor(history.state), deterministic=True), {}
                else:
                    action, rec = plan(world_model_context(frames, actions), history.state, guided=arm == "guided")
            a_np = action[0].cpu().numpy()  # forces sync
            latency.append(time.perf_counter() - t0)
            records.append(rec)
            image, reward, end, trunc, _ = env.step(a_np)
            rewards.append(float(reward))
            actions.append(action[0])
            for name, fn in probes.items():
                locomotion[name].append(float(fn()))
            if end or trunc or (args.max_decisions and step + 1 >= args.max_decisions):
                break
            obs = observation(image)
            frames.append(obs[0])
            history.advance(obs, torch.tensor([False], device=device))
    finally:
        env.close()
    return dict(arm=arm, seed=seed, return_=float(np.sum(rewards)), decisions=len(rewards), complete=bool(end or trunc),
                rewards=rewards, locomotion=locomotion, latency_s=latency, latency_median_s=float(np.median(latency)),
                latency_p95_s=float(np.percentile(latency, 95)), plan_records=records if arm != "actor" else None)


results = {}
for arm in args.arms.split(","):
    for seed in args.seeds:
        t0 = time.time()
        r = run_episode(arm, seed)
        r["wall_s"] = time.time() - t0
        (out / f"episode_{arm}_{seed}.json").write_text(json.dumps(r))
        results[(arm, seed)] = r
        extra = ""
        if arm == "guided":
            recs = r["plan_records"]
            extra = (f" actor_seq_selected={np.mean([x['best_is_actor_seq'] for x in recs]):.2f}"
                     f" actor_seq_rank_median={np.median([x['actor_seq_rank'] for x in recs]):.0f}")
        print(f"{arm:6s} seed {seed}: return {r['return_']:.2f} decisions {r['decisions']} "
              f"median {r['latency_median_s']*1e3:.1f} ms p95 {r['latency_p95_s']*1e3:.1f} ms wall {r['wall_s']:.0f}s{extra}",
              flush=True)

existing = None
if args.existing_evaluator:
    diag_cfg = OmegaConf.create(dict(output_dir=str(out / "existing_evaluator"), evaluation_seeds=args.seeds))
    existing = PMPORunDiagnostic(diag_cfg, ac, cfg.env.test).evaluate()
    existing = dict(eval_returns=existing["eval_returns"], eval_lengths=existing["eval_lengths"],
                    eval_return_mean=existing["eval_return_mean"])
    print("existing evaluator:", existing, flush=True)

checksum_after = checksum()
episodes = {(e["arm"], e["seed"]): e for e in
            ({k: v for k, v in r.items() if k not in ("rewards", "locomotion", "latency_s", "plan_records")}
             for r in results.values())}
summary = dict(settings=settings, weights_checksum_after=checksum_after, weights_unchanged=checksum_after == checksum_before,
               existing_evaluator=existing, invocations=[dict(arms=args.arms, seeds=args.seeds)])
previous = out / "summary.json"
if previous.exists():  # a later invocation in the same directory (e.g. planners after the parity run): merge
    old = json.loads(previous.read_text())
    if old["settings"]["ckpt"] != settings["ckpt"]:
        raise SystemExit(f"{previous} belongs to another checkpoint")
    episodes = {**{(e["arm"], e["seed"]): e for e in old["episodes"]}, **episodes}
    summary["existing_evaluator"] = existing or old.get("existing_evaluator")
    summary["weights_unchanged"] = summary["weights_unchanged"] and old["weights_unchanged"] \
        and old["weights_checksum_after"] == checksum_before
    summary["invocations"] = old.get("invocations", []) + summary["invocations"]
summary["episodes"] = list(episodes.values())
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("weights unchanged:", checksum_after == checksum_before, flush=True)
