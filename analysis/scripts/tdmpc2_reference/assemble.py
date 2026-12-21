"""Combine the per-method outputs of wm_fidelity.py into a per-clip CSV, a compact report and side-by-side videos.

Usage: python assemble.py <results root> --tasks cartpole-balance cartpole-balance-sparse ...
Reads  <root>/reference/<task>/{summary.json,clips.json,seed_S.npz}, <root>/models/<method>/<run>/{clips.csv,steps.csv,
       settings.json,predictions/*.npz}
Writes <root>/per_clip.csv (one row per method x clip x head, mean over noise seeds), <root>/per_clip_noise_seeds.csv,
       <root>/frame_error_by_horizon.csv, <root>/report_data.md, <root>/videos/<clip>.gif, <root>/contact/<task>.png
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument("root")
p.add_argument("--tasks", nargs="+", required=True)
args = p.parse_args()
root = Path(args.root)
METHODS = ["uniform", "lcg", "laplace-ensemble", "full-ensemble", "plan2explore"]
LABEL = {"uniform": "Uniform", "lcg": "LCG", "laplace-ensemble": "Laplace ens.", "full-ensemble": "Full ens.",
         "plan2explore": "Plan2Explore"}
RUN = lambda t: "cartpole-balance" if t.startswith("cartpole-balance") else "cartpole-swingup" if t.startswith(
    "cartpole-swingup") else t.split("-")[0]

rows, steps, settings = [], [], {}
for m in METHODS:
    for run in sorted({RUN(t) for t in args.tasks}):
        d = root / "models" / m / run
        settings[(m, run)] = json.loads((d / "settings.json").read_text())
        rows += [dict(r) for r in csv.DictReader((d / "clips.csv").open())]
        steps += [dict(r) for r in csv.DictReader((d / "steps.csv").open())]
rows = [r for r in rows if r["reference_task"] in args.tasks]
clip_ids = {r["clip_id"] for r in rows}
steps = [s for s in steps if s["clip_id"] in clip_ids]
F = lambda x: float(x)

# ---- per-clip CSV: mean over noise seeds ----
num = ["frame_mse_mean", "frame_mse_k1", "frame_mse_k5", "frame_mse_k10", "true_sum", "real_pred_sum", "imag_pred_sum",
       "real_mae", "imag_mae", "imag_vs_real_pred_mae"]
grp = defaultdict(list)
for r in rows:
    grp[(r["method"], r["clip_id"], r["head"])].append(r)
per_clip = []
for (m, cid, head), rs in grp.items():
    r0 = rs[0]
    out = {k: r0[k] for k in ("method", "reference_task", "seed", "phase", "label", "t0", "clip_id", "head",
                              "head_is_reference_task")}
    out["noise_seeds"] = len(rs)
    for k in num:
        out[k] = float(np.mean([F(r[k]) for r in rs]))
    out["imag_pred_sum_min"] = min(F(r["imag_pred_sum"]) for r in rs)
    out["imag_pred_sum_max"] = max(F(r["imag_pred_sum"]) for r in rs)
    per_clip.append(out)
per_clip.sort(key=lambda r: (args.tasks.index(r["reference_task"]), int(r["seed"]), r["phase"], METHODS.index(r["method"]), r["head"]))
for name, data in (("per_clip.csv", per_clip), ("per_clip_noise_seeds.csv", rows)):
    with open(root / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

# ---- frame error by horizon ----
fe = defaultdict(list)
for s in steps:
    if s["head"] != s["clip_id"].split("_seed")[0].split("-", 1)[1].replace("-", "_"):
        continue  # frame error is head-independent: count each (clip, seed, k) once
    task = s["clip_id"].split("_seed")[0]
    phase = s["clip_id"].split("_")[2]
    fe[(task, phase, s["method"], int(s["k"]))].append(F(s["frame_mse"]))
fe_rows = [dict(task=t, phase=ph, method=m, k=k, frame_mse=float(np.mean(v)), n=len(v)) for (t, ph, m, k), v in sorted(fe.items())]
with open(root / "frame_error_by_horizon.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(fe_rows[0]))
    w.writeheader()
    w.writerows(fe_rows)

# ---- videos and contact sheets (noise seed 0) ----
(root / "videos").mkdir(exist_ok=True)
(root / "contact").mkdir(exist_ok=True)
SC, TILE = 3, 192


def img(a):
    return Image.fromarray(a).resize((TILE, TILE), Image.NEAREST)


for task in args.tasks:
    ref = root / "reference" / task
    rs = json.loads((ref / "summary.json").read_text())
    head = rs["reference_task"]
    clips = json.loads((ref / "clips.json").read_text())["clips"]
    sheet_rows = []
    for c in clips:
        cid = f"{c['task']}_seed{c['seed']}_{c['phase']}_t{c['t0']}"
        real = np.load(ref / f"seed_{c['seed']}.npz")
        K, t0 = len(c["real_rewards"]), c["t0"]
        real_frames = real["frames"][t0:t0 + K + 1]
        true_r = real["rewards"][t0:t0 + K, rs["task_names"].index(head)]
        preds = {}
        for m in METHODS:
            z = np.load(root / "models" / m / RUN(task) / "predictions" / f"{cid}.npz")
            preds[m] = (z["pred"][0], z[f"rew_real_{head}"], z[f"rew_imag_{head}"][0], z["mse"][0])
        frames = []
        for k in range(K + 1):
            cols = 1 + len(METHODS)
            canvas = Image.new("RGB", (cols * (TILE + 4), 30 + TILE + 46), "white")
            d = ImageDraw.Draw(canvas)
            d.text((4, 2), f"{cid}  step k={k}/{K}  head={head}  (noise seed 0)", fill="black")
            tiles = [("real (TD-MPC2)", real_frames[k], f"true r={true_r[k-1]:.2f}" if k else "history end", "")]
            for m in METHODS:
                f, rr, ri, mse = preds[m]
                tiles.append((LABEL[m], real_frames[0] if k == 0 else f[k - 1],
                              f"r_real={rr[k-1]:.2f} r_imag={ri[k-1]:.2f}" if k else "real start",
                              f"mse={mse[k-1]:.4f}" if k else ""))
            for j, (lab, a, t1, t2) in enumerate(tiles):
                x = j * (TILE + 4)
                d.text((x + 4, 16), lab, fill="black")
                canvas.paste(img(a), (x, 30))
                d.text((x + 4, 30 + TILE + 4), t1, fill="black")
                d.text((x + 4, 30 + TILE + 20), t2, fill="black")
            frames.append(canvas)
        frames[0].save(root / "videos" / f"{cid}.gif", save_all=True, append_images=frames[1:], duration=500, loop=0)
        sheet_rows.append([real_frames[-1]] + [preds[m][0][-1] for m in METHODS])
    # contact sheet: rows = clips, columns = real | methods at k = K
    n = len(sheet_rows)
    sheet = Image.new("RGB", (6 * 132, 16 + n * 132), "white")
    d = ImageDraw.Draw(sheet)
    for j, lab in enumerate(["real"] + [LABEL[m] for m in METHODS]):
        d.text((j * 132 + 2, 2), lab, fill="black")
    for i, r in enumerate(sheet_rows):
        for j, a in enumerate(r):
            sheet.paste(Image.fromarray(a).resize((128, 128), Image.NEAREST), (j * 132, 16 + i * 132))
    sheet.save(root / "contact" / f"{task}_k10.png")

# ---- report data (markdown) ----
L = ["# TD-MPC2 reference rollout fidelity: data tables", ""]
L += ["## Reference controllers (official TD-MPC2 5M single-task checkpoints)", "",
      "| task | checkpoint | seeds | reference-task return per seed | other label returns (mean) | alignment checks |",
      "| --- | --- | --- | --- | --- | --- |"]
for task in args.tasks:
    rs = json.loads((root / "reference" / task / "summary.json").read_text())
    eps = rs["episodes"]
    others = {t: np.mean([e["returns"][t] for e in eps]) for t in rs["task_names"] if t != rs["reference_task"]}
    ok = all(e["replay_reproduces_frames_and_rewards"] and e["rerender_reproduces_frames"] and
             e["state_max_abs_diff_vs_tdmpc2_env"] == 0 for e in eps)
    L.append(f"| {task} | `{Path(rs['checkpoint']).name}` | {', '.join(str(e['seed']) for e in eps)} | "
             + ", ".join(f"{e['reference_return']:.0f}" for e in eps) + " | "
             + ", ".join(f"{t} {v:.0f}" for t, v in others.items()) + f" | {'all pass' if ok else 'FAIL'} |")
L += ["", "## Clips", "", "| task | seed | phase | label | onset t* | t0 (decisions) | env steps | true reward of the 10 decisions |",
      "| --- | --- | --- | --- | --- | --- | --- | --- |"]
for task in args.tasks:
    cj = json.loads((root / "reference" / task / "clips.json").read_text())
    for c in cj["clips"]:
        L.append(f"| {task} | {c['seed']} | {c['phase']} | {c['label']} | {c['onset']} | {c['t0']}–{c['t0'] + 9} | "
                 f"{2 * c['t0']}–{2 * (c['t0'] + 10)} | " + " ".join(f"{x:.2f}" for x in c["real_rewards"]) + " |")
    for f in cj["flags"]:
        L.append(f"| {task} | {f['seed']} | FLAG | {f['reason']} | | | | |")
L += ["", "## Frame error by horizon (MSE in [-1, 1] pixel units, mean over clips x 3 noise seeds)", ""]
for task in args.tasks:
    for ph in ("starting", "sustained"):
        L += [f"**{task}, {ph}**", "", "| method | " + " | ".join(f"k={k}" for k in range(1, 11)) + " |",
              "| --- |" + " --- |" * 10]
        for m in METHODS:
            v = [next((r["frame_mse"] for r in fe_rows if r["task"] == task and r["phase"] == ph and r["method"] == m
                       and r["k"] == k), float("nan")) for k in range(1, 11)]
            L.append(f"| {LABEL[m]} | " + " | ".join(f"{x:.4f}" for x in v) + " |")
        L.append("")
L += ["## Reward heads: 10-step sums and per-step error (reference-task head; mean over the task's clips)", "",
      "| task | phase | method | true sum | head on real frames | head on imagined frames | MAE real | MAE imagined | |imag − real| per step |",
      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for task in args.tasks:
    for ph in ("starting", "sustained"):
        for m in METHODS:
            rs_ = [r for r in per_clip if r["reference_task"] == task and r["phase"] == ph and r["method"] == m
                   and r["head_is_reference_task"] == "True"]
            if not rs_:
                continue
            mean = lambda k: np.mean([r[k] for r in rs_])
            L.append(f"| {task} | {ph} | {LABEL[m]} | {mean('true_sum'):.2f} | {mean('real_pred_sum'):.2f} | "
                     f"{mean('imag_pred_sum'):.2f} | {mean('real_mae'):.3f} | {mean('imag_mae'):.3f} | "
                     f"{mean('imag_vs_real_pred_mae'):.3f} |")
L += ["", "## Reproducibility", ""]
for (m, run), s in sorted(settings.items()):
    L.append(f"- **{LABEL[m]} / {run}:** denoiser `{s['milestone']}` member {s['member_index']} "
             f"(sha256 {s['member_sha256'][:12]}…); heads " + ", ".join(f"`{h['path']}`" for h in s["heads"].values()))
s0 = next(iter(settings.values()))
L += [f"- Sampler (all): {json.dumps(s0['sampler'])}; noise seeds {s0['noise_seeds']}; {s0['noise_rule']}; "
      f"script sha256 {s0['script_sha256'][:12]}…", ""]
(root / "report_data.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[:12]))
print("per_clip rows", len(per_clip), "videos", len(list((root / "videos").glob("*.gif"))))
