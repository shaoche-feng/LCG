"""Select the starting/sustained 10-decision clips of each reference episode (same clips for every method).

Rule (reference task's true per-decision reward r_t, action repeat 2, so r_t in [0, 2]):
  level L      = median of r over decisions 250..499 (the episode's sustained behaviour)
  threshold    = 0.8 * L;  onset t* = first decision with r_t >= threshold
  starting     : window [t0, t0+10) with t0 = max(3, t* - 5) (covers the onset); t0 = 3 is the first decision with a
                 full 4-frame real history. If t* <= 3 the behaviour is present from the reset: the clip is the
                 episode start (label 'from_reset').
  sustained    : first t0 >= max(250, t* + 20) with r_t >= threshold for all 10 decisions of the window.
  A seed whose L < min_level (reference not doing the task) gets no clips and is flagged.
History given to the models: frames t0-3..t0 and actions t0-3..t0-1; replayed actions t0..t0+9; targets frames
t0+1..t0+10 and rewards r_t0..r_t0+9.

Usage: python select_clips.py <reference dir> [--min-level 0.1]
"""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("ref_dir")
p.add_argument("--length", type=int, default=10)
p.add_argument("--min-level", type=float, default=0.1)
args = p.parse_args()
ref = Path(args.ref_dir)
summary = json.loads((ref / "summary.json").read_text())
k_ref = summary["task_names"].index(summary["reference_task"])
K, H = args.length, 3
clips, flags = [], []
for ep in summary["episodes"]:
    seed = ep["seed"]
    r = np.load(ref / f"seed_{seed}.npz")["rewards"][:, k_ref]
    T = len(r)
    level = float(np.median(r[250:]))
    entry = dict(task=summary["task"], seed=seed, level=level, threshold=0.8 * level)
    if level < args.min_level:
        flags.append(dict(entry, reason=f"sustained level {level:.3f} < {args.min_level}: reference not doing the task"))
        continue
    th = 0.8 * level
    above = np.where(r >= th)[0]
    onset = int(above[0])
    if onset <= H:
        t0, label = H, "from_reset"
    else:
        t0, label = max(H, onset - 5), "onset"
    clips.append(dict(entry, phase="starting", label=label, onset=onset, t0=int(t0),
                      real_rewards=r[t0:t0 + K].tolist()))
    for t in range(max(250, onset + 20), T - K + 1):
        if (r[t:t + K] >= th).all():
            clips.append(dict(entry, phase="sustained", label="all_above_threshold", onset=onset, t0=int(t),
                              real_rewards=r[t:t + K].tolist()))
            break
    else:
        flags.append(dict(entry, reason="no sustained window"))
out = dict(rule=__doc__.split("Usage")[0].strip(), length=K, history_frames=H + 1, clips=clips, flags=flags)
(ref / "clips.json").write_text(json.dumps(out, indent=2))
for c in clips:
    print(c["task"], c["seed"], c["phase"], c["label"], "onset", c["onset"], "t0", c["t0"],
          f"level {c['level']:.3f}", "r", " ".join(f"{x:.2f}" for x in c["real_rewards"]))
for f in flags:
    print("FLAG", f)
