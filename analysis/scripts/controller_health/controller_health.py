"""Controller-health analysis of the seed-1 Gaussian H10 EMA runs from exported W&B history.

Usage: python controller_health.py <data_dir> <out_dir>
<data_dir>/<task>/wandb_history.csv (from wb_export.py). Writes plots, per-epoch tables and summary.json.
All numbers come from the W&B history; epochs.csv (pmpo_diagnostic/epochs.jsonl) is used only as a cross-check
and for per-episode evaluation returns.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
TASKS = ["walker-walk", "walker-run"]
REF = "reference-h10ema5bc11033-walker-walk"
AC = "actor_critic/train/"
EPOCH_UPDATES = 400  # PMPO updates per epoch after epoch 1 (epoch 1: 5000)
BLOCK_EPOCHS = 20  # epoch block for trend tables
COLLECTION_END_EPOCH = 190  # real_env_steps reaches 100k here; epochs 191-240 train on a fixed dataset

AC_KEYS = ["return_mean", "return_std", "value_mean", "value_bias", "value_target_correlation", "loss_value",
           "loss_value_target", "loss_slowreg", "slow_value_gap", "slow_value_mean", "policy_entropy", "pretanh_std_mean",
           "pretanh_std_min", "pretanh_std_near_floor_fraction", "pretanh_mean_abs_gt_3_fraction", "near_lower_fraction",
           "near_upper_fraction", "tanh_inverse_limited_fraction", "actor_grad_norm", "value_grad_norm", "kl_prior",
           "kl_initial", "positive_fraction", "advantage_std", "stack_temporal_difference_mean",
           *[f"policy_conditional_std_{d}" for d in range(6)], *[f"action_std_{d}" for d in range(6)]]
WM_KEYS = ["denoiser/train/loss_denoising", "denoiser/test/loss_denoising", "rew_end_model/train/loss_rew",
           "rew_end_model/test/loss_rew", "rew_end_model/train/loss_end", "rew_end_model/test/loss_end",
           "denoiser/train/grad_norm_before_clip", "rew_end_model/train/grad_norm_before_clip"]


def epoch_table(task):
    h = pd.read_csv(DATA / task / "wandb_history.csv", low_memory=False)
    h = h.sort_values("_step").reset_index(drop=True)
    # Epoch boundaries: one eval row per epoch carrying pmpo/actor_update and pmpo/real_env_steps.
    ev = h[h["eval/return_mean"].notna()][["_step", "pmpo/actor_update", "pmpo/real_env_steps", "eval/return_mean",
                                            "eval/return_median", "eval/return_std", "eval/return_min",
                                            "eval/return_max"]].reset_index(drop=True)
    ev.insert(0, "epoch", np.arange(1, len(ev) + 1))
    # Trainer flushes an epoch's component rows (collection, world model, PMPO updates) right AFTER that
    # epoch's eval row, so epoch e owns the rows in [eval_e, eval_{e+1}). Verified against epochs.jsonl.
    bounds = np.concatenate([ev["_step"].to_numpy(), [np.inf]])
    h["epoch"] = pd.cut(h["_step"], bounds, labels=ev["epoch"], right=False).astype(float)
    ac = h[h[AC + "loss_actor"].notna()]
    agg = ac.groupby("epoch")[[AC + k for k in AC_KEYS]].mean()
    agg.columns = [c.removeprefix(AC) for c in agg.columns]
    agg["ac_updates"] = ac.groupby("epoch").size()
    # Extremes within the epoch (saturation / std collapse can be transient).
    agg["pretanh_std_min_epoch"] = ac.groupby("epoch")[AC + "pretanh_std_min"].min()
    agg["actor_grad_norm_max"] = ac.groupby("epoch")[AC + "actor_grad_norm"].max()
    agg["value_grad_norm_max"] = ac.groupby("epoch")[AC + "value_grad_norm"].max()
    wm = h.groupby("epoch")[[k for k in WM_KEYS if k in h]].mean()
    coll = h[h["return"].notna()].groupby("epoch")["return"].agg(["mean", "count"])
    coll.columns = ["train_episode_return_mean", "train_episodes"]
    t = ev.set_index("epoch").join(agg).join(wm).join(coll).reset_index()
    t["steps"] = t["pmpo/real_env_steps"]
    t["eval_roll10"] = t["eval/return_mean"].rolling(10, min_periods=1).mean()
    t["imag_roll10"] = t["return_mean"].rolling(10, min_periods=1).mean()
    return h, t


def crosscheck(task, t):
    p = DATA / task / "epochs.csv"
    if not p.exists():
        return None
    e = pd.read_csv(p)
    m = t.merge(e, on="epoch", suffixes=("", "_jsonl"))
    return dict(epochs_wandb=len(t), epochs_jsonl=len(e),
                eval_mean_max_abs_diff=float((m["eval/return_mean"] - m["eval_return_mean"]).abs().max()),
                steps_match=bool((m["steps"] == m["real_training_steps"]).all()),
                return_mean_max_abs_diff=float((m["return_mean"] - m["return_mean_jsonl"]).abs().max()),
                updates_match=bool((m["ac_updates"] == m["controller_updates"]).all()))


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.polyfit(x[ok] / 10, y[ok], 1)[0]) if ok.sum() > 2 else float("nan")  # per 10 epochs


def summarise(task, t):
    e = t["eval/return_mean"]
    i0, ib, il = 0, int(e.idxmax()), len(t) - 1
    row = lambda i: dict(epoch=int(t.epoch[i]), steps=int(t.steps[i]), mean=float(e[i]),
                         std=float(t["eval/return_std"][i]), min=float(t["eval/return_min"][i]),
                         max=float(t["eval/return_max"][i]), episodes=4)
    rb = int(t["eval_roll10"].idxmax())
    blocks = []
    for lo in range(0, len(t), BLOCK_EPOCHS):
        b = t.iloc[lo:lo + BLOCK_EPOCHS]
        blocks.append(dict(epochs=f"{int(b.epoch.min())}-{int(b.epoch.max())}",
                           steps=f"{int(b.steps.min()) // 1000}-{int(b.steps.max()) // 1000}k",
                           eval_mean=float(b["eval/return_mean"].mean()), eval_epoch_sd=float(b["eval/return_mean"].std()),
                           eval_min_epoch=float(b["eval/return_mean"].min()), eval_max_epoch=float(b["eval/return_mean"].max()),
                           imag_return_mean=float(b["return_mean"].mean()), value_mean=float(b["value_mean"].mean()),
                           train_ep_return=float(b["train_episode_return_mean"].mean()),
                           eval_slope_per10ep=slope(b.epoch, b["eval/return_mean"]),
                           imag_slope_per10ep=slope(b.epoch, b["return_mean"])))
    # Divergence windows: 20-epoch sliding slopes, imagined up while real flat/down.
    w = 20
    div = []
    for s in range(0, len(t) - w + 1, 5):
        seg = t.iloc[s:s + w]
        es, isl = slope(seg.epoch, seg["eval/return_mean"]), slope(seg.epoch, seg["return_mean"])
        div.append(dict(start_epoch=int(seg.epoch.iloc[0]), end_epoch=int(seg.epoch.iloc[-1]), eval_slope=es, imag_slope=isl,
                        eval_mean=float(seg["eval/return_mean"].mean()), imag_mean=float(seg["return_mean"].mean())))
    d = pd.DataFrame(div)
    rel_imag = d.imag_slope / d.imag_mean.abs().clip(lower=1e-9)
    d["diverging"] = (rel_imag > 0.02) & (d.eval_slope <= 0)
    # Final window vs best rolling window.
    last = t.tail(20)
    return dict(
        initial=row(i0), best_single_epoch=row(ib), final=row(il),
        best_roll10=dict(end_epoch=int(t.epoch[rb]), end_steps=int(t.steps[rb]), mean=float(t["eval_roll10"][rb])),
        final_roll10=float(t["eval_roll10"].iloc[-1]),
        last20_mean=float(last["eval/return_mean"].mean()), last20_epoch_sd=float(last["eval/return_mean"].std()),
        last20_episode_min=float(last["eval/return_min"].min()),
        at_collection_end=row(COLLECTION_END_EPOCH - 1),
        roll10_at_collection_end=float(t["eval_roll10"][COLLECTION_END_EPOCH - 1]),
        post_collection_mean=float(e[t.epoch > COLLECTION_END_EPOCH].mean()),
        epochs_171_190_mean=float(e[(t.epoch > 170) & (t.epoch <= 190)].mean()),
        epochs_below_167=int((e < 167).sum()), epochs_below_167_after_epoch90=int(((e < 167) & (t.epoch > 90)).sum()),
        episodes_below_167_after_epoch90=int((t[t.epoch > 90]["eval/return_min"] < 167).sum()),
        blocks=blocks, divergence_windows=d[d.diverging].to_dict("records"), sliding=d.to_dict("records"))


def plot_returns(tables, ref):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), sharex=True)
    for col, task in enumerate(TASKS):
        t = tables[task]
        ax = axes[0, col]
        ax.fill_between(t.epoch, t["eval/return_min"], t["eval/return_max"], alpha=0.2, color="C0", label="eval min–max (4 eps)")
        ax.plot(t.epoch, t["eval/return_mean"], color="C0", lw=0.8, alpha=0.6, label="eval/return_mean (seeds 1001–1004, det.)")
        ax.plot(t.epoch, t["eval_roll10"], color="C0", lw=2, label="10-epoch rolling mean")
        ax.plot(t.epoch, t["train_episode_return_mean"], color="C2", lw=0.8, alpha=0.7, label="return (train collection, stochastic)")
        if task == "walker-walk" and ref is not None:
            ax.plot(ref.epoch, ref["eval/return_mean"].rolling(10, min_periods=1).mean(), color="C3", lw=1.5, ls="--",
                    label="h10ema5bc11033 (historical) rolling-10")
        ax.axhline(167, color="grey", ls=":", lw=1)
        ax.set_title(f"{task} s1 — real-environment returns")
        ax.set_ylabel("episode return")
        ax.legend(fontsize=7, loc="upper left")
        ax = axes[1, col]
        ax.plot(t.epoch, t["return_mean"], color="C1", lw=0.8, alpha=0.6, label="actor_critic/train/return_mean (λ-return, epoch mean)")
        ax.plot(t.epoch, t["imag_roll10"], color="C1", lw=2, label="10-epoch rolling mean")
        ax.plot(t.epoch, t["value_mean"], color="C4", lw=1, label="actor_critic/train/value_mean")
        if task == "walker-walk" and ref is not None:
            ax.plot(ref.epoch, ref["return_mean"].rolling(10, min_periods=1).mean(), color="C3", lw=1.5, ls="--",
                    label="h10ema5bc11033 return_mean rolling-10")
        ax.set_title(f"{task} s1 — imagined returns (world model, H=10)")
        ax.set_xlabel("epoch (500 real steps each until epoch 190; 400 PMPO updates each)")
        ax.set_ylabel("imagined λ-return")
        ax.legend(fontsize=7, loc="upper left")
    for a in axes.flat:
        a.axvline(COLLECTION_END_EPOCH, color="k", ls="--", lw=0.8, alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "returns_real_vs_imagined.png", dpi=130)
    plt.close(fig)


PANELS = [
    ("critic loss", ["loss_value", "loss_value_target", "loss_slowreg"], True),
    ("value vs target", ["value_mean", "return_mean", "slow_value_mean"], False),
    ("value bias / corr", ["value_bias", "value_target_correlation", "slow_value_gap"], False),
    ("entropy", ["policy_entropy"], False),
    ("Gaussian std (pre-tanh)", ["pretanh_std_mean", "pretanh_std_min_epoch", "pretanh_std_near_floor_fraction"], False),
    ("action std per dim (env units)", [f"policy_conditional_std_{d}" for d in range(6)], False),
    ("saturation", ["near_lower_fraction", "near_upper_fraction", "tanh_inverse_limited_fraction", "pretanh_mean_abs_gt_3_fraction"], False),
    ("grad norms", ["actor_grad_norm", "value_grad_norm", "actor_grad_norm_max", "value_grad_norm_max"], True),
    ("KL / advantage sign", ["kl_prior", "kl_initial", "positive_fraction"], False),
    ("world model losses", ["denoiser/train/loss_denoising", "denoiser/test/loss_denoising"], True),
    ("reward/end model", ["rew_end_model/train/loss_rew", "rew_end_model/test/loss_rew", "rew_end_model/test/loss_end"], True),
    ("rollout frame change", ["stack_temporal_difference_mean"], False),
]


def plot_diagnostics(task, t):
    fig, axes = plt.subplots(5, 3, figsize=(16, 19), sharex=True)
    ax = axes[0, 0]
    ax.plot(t.epoch, t["eval/return_mean"], lw=0.7, alpha=0.5)
    ax.plot(t.epoch, t["eval_roll10"], lw=2)
    ax.set_title("eval/return_mean (+ rolling-10)")
    for ax, (title, keys, logy) in zip(axes.flat[1:], PANELS):
        for k in keys:
            if k in t:
                s = t[["epoch", k]].dropna()  # test-split losses exist only every 10th epoch
                sparse = len(s) < len(t) // 2
                ax.plot(s.epoch, s[k], lw=1, marker="o" if sparse else None, ms=3,
                        label=(k if "/" in k else k) + (" (every 10 ep)" if sparse else ""))
        if logy:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.legend(fontsize=6)
    for ax in axes.flat[1 + len(PANELS):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("epoch (500 real steps each until epoch 190; 400 PMPO updates each)")
    for a in axes.flat[:1 + len(PANELS)]:
        a.axvline(COLLECTION_END_EPOCH, color="k", ls="--", lw=0.8, alpha=0.5)
    fig.suptitle(f"{task} seed 1 — controller and world-model diagnostics (epoch means of W&B per-update rows; "
                 f"dashed = collection ends, epoch {COLLECTION_END_EPOCH})")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT / f"diagnostics_{task}.png", dpi=110)
    plt.close(fig)


def correlations(t):
    # Epoch-level association of eval change with diagnostics (descriptive, autocorrelated).
    keys = ["return_mean", "value_bias", "value_target_correlation", "loss_value_target", "policy_entropy", "pretanh_std_mean",
            "near_lower_fraction", "near_upper_fraction", "actor_grad_norm", "value_grad_norm", "kl_prior",
            "rew_end_model/test/loss_rew", "denoiser/test/loss_denoising"]
    later = t[t.epoch > 30]
    return {k: float(later["eval_roll10"].corr(later[k].rolling(10, min_periods=1).mean())) for k in keys if k in t}


tables, summary = {}, {}
for task in TASKS:
    h, t = epoch_table(task)
    tables[task] = t
    t.to_csv(OUT / f"epoch_metrics_{task}.csv", index=False)
    summary[task] = dict(**summarise(task, t), crosscheck=crosscheck(task, t), corr_with_eval_roll10_after_epoch30=correlations(t),
                         missing=[k for k in [AC + "value_target_correlation", "imagined_reward_sum", "video"] if k not in h])
    plot_diagnostics(task, t)
ref = None
if (DATA / REF / "wandb_history.csv").exists():
    try:
        _, ref = epoch_table(REF)
        ref.to_csv(OUT / f"epoch_metrics_{REF}.csv", index=False)
        summary[REF] = summarise(REF, ref)
        summary[REF].pop("sliding")
    except Exception as exc:  # noqa: BLE001
        summary[REF] = dict(error=repr(exc))
plot_returns(tables, ref)
for task in TASKS:
    summary[task].pop("sliding")
(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
print(json.dumps(summary, indent=1, default=float))
