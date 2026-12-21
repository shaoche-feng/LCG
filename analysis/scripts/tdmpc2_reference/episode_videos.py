"""Side-by-side whole-episode videos: real TD-MPC2 episode | each method's denoiser replaying the same actions.

Layout 3x2: real | Uniform | LCG / Laplace | Full ens. | Plan2Explore. Decisions 0..3 are the real history (shared);
from decision 4 on every method shows its own open-loop prediction. Overlays: decision, cumulative true reward of the
reference task (real tile) and cumulative reward from the method's own reference-task head on its imagined frames.
Usage: python episode_videos.py <results root> [--fps 25]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("root")
p.add_argument("--fps", type=int, default=25)
args = p.parse_args()
root = Path(args.root)
M = ["uniform", "lcg", "laplace-ensemble", "full-ensemble", "plan2explore"]
LAB = {"uniform": "Uniform", "lcg": "LCG", "laplace-ensemble": "Laplace ens.", "full-ensemble": "Full ens.",
       "plan2explore": "Plan2Explore"}
RUN = lambda t: "cartpole-balance" if t.startswith("cartpole-balance") else "cartpole-swingup" if t.startswith(
    "cartpole-swingup") else t.split("-")[0]
TILE = 256
out_dir = root / "episode_videos"
out_dir.mkdir(exist_ok=True)


def put(img, lines):
    for i, s in enumerate(lines):
        y = 16 + 16 * i
        cv2.putText(img, s, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, s, (5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


rows = []
for task in ["cartpole-balance", "cartpole-balance-sparse", "cartpole-swingup", "cartpole-swingup-sparse",
             "walker-stand", "walker-walk", "walker-run", "hopper-stand", "hopper-hop"]:
    rs = json.loads((root / "reference" / task / "summary.json").read_text())
    head = rs["reference_task"]
    for seed in [1001]:
        real = np.load(root / "reference" / task / f"seed_{seed}.npz")
        frames, true_r = real["frames"], real["rewards"][:, rs["task_names"].index(head)]
        preds = {m: np.load(root / "episodes" / m / RUN(task) / "episodes" / f"{task}_seed{seed}.npz") for m in M}
        first = int(preds[M[0]]["first_step"])  # 3: frames 0..3 are real history
        T = len(frames) - 1
        path = out_dir / f"{task}_seed{seed}.mp4"
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (3 * TILE, 2 * TILE))
        cum = {m: np.concatenate([[0.0], np.cumsum(preds[m][f"rew_imag_{head}"][0])]) for m in M}
        for t in range(T + 1):
            tiles = []
            real_tile = cv2.resize(frames[t], (TILE, TILE), interpolation=cv2.INTER_NEAREST)[:, :, ::-1].copy()
            tiles.append(put(real_tile, ["real (TD-MPC2)", f"decision {t}/{T}",
                                         f"true {head}: {true_r[:t].sum():.0f}"]))
            for m in M:
                if t <= first:
                    a, note = frames[t], "real history"
                    val = ""
                else:
                    a, note = preds[m]["pred"][0, t - first - 1], f"imagined {t - first}"
                    val = f"head {head}: {cum[m][t - first]:.0f}"
                img = cv2.resize(a, (TILE, TILE), interpolation=cv2.INTER_NEAREST)[:, :, ::-1].copy()
                tiles.append(put(img, [LAB[m], note, val]))
            grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
            w.write(grid)
        w.release()
        row = dict(task=task, seed=seed, true_return=float(true_r[first:].sum()),
                   **{f"{m}_head_imagined": float(cum[m][-1]) for m in M},
                   **{f"{m}_head_real": float(preds[m][f"rew_real_{head}"].sum()) for m in M})
        rows.append(row)
        print(path.name, " | ".join(f"{LAB[m]} {cum[m][-1]:.0f}" for m in M), f"| true {row['true_return']:.0f}", flush=True)
(out_dir / "summary.json").write_text(json.dumps(rows, indent=2))
