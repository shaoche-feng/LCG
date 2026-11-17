"""Summarize a cem_planner_eval.py output directory into report.md and results.csv.

Usage: python cem_report.py <out_dir> [--recorded 256.26 82.25 254.23 82.74]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--recorded", type=float, nargs="*", default=None,
               help="actor returns logged in-training for the same seeds (epochs.jsonl eval_returns)")
args = p.parse_args()
out = Path(args.out)
summary = json.loads((out / "summary.json").read_text())
settings = summary["settings"]
seeds = settings["seeds"]
arms = [a for a in ("actor", "cem", "guided") if (out / f"episode_{a}_{seeds[0]}.json").exists()]
names = {"actor": "Actor only", "cem": "CEM-only", "guided": "Actor-guided CEM"}
ep = {(a, s): json.loads((out / f"episode_{a}_{s}.json").read_text()) for a in arms for s in seeds}
ret = {a: np.array([ep[a, s]["return_"] for s in seeds]) for a in arms}
lat = {a: np.concatenate([ep[a, s]["latency_s"] for s in seeds]) for a in arms}

with open(out / "results.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arm", "seed", "return", "decisions", "complete", "latency_median_s", "latency_p95_s", "wall_s"])
    for a in arms:
        for s in seeds:
            e = ep[a, s]
            w.writerow([a, s, f"{e['return_']:.4f}", e["decisions"], e["complete"], f"{e['latency_median_s']:.4f}",
                        f"{e['latency_p95_s']:.4f}", f"{e['wall_s']:.1f}"])

L = [f"# Actor vs CEM vs actor-guided CEM — {settings['task']} seed {settings['seed']}, update {settings['updates']}", ""]
L += [f"Checkpoint: `{settings['ckpt']}`", "",
      f"Planner: H={settings['planner']['horizon']}, {settings['planner']['candidates']} candidates/iteration, "
      f"{settings['planner']['iters']} iterations, {settings['planner']['elites']} elites; gamma={settings['gamma']}; "
      f"CEM-only init std {settings['planner']['cem_init_std_fraction_of_half_width']}×half-width at the bound midpoint; "
      f"guided init std {settings['planner']['guided_init_std_fraction_of_half_width']}×half-width at the actor rollout.",
      f"Weights unchanged: {summary['weights_unchanged']}; snapshot cross-check mismatches: "
      f"{(settings.get('weights_check') or {}).get('n_mismatched')}", ""]
L += ["## Real episode return", "", "| Seed | " + " | ".join(names[a] for a in arms) + " |",
      "|---|" + "---|" * len(arms)]
for i, s in enumerate(seeds):
    L.append(f"| {s} | " + " | ".join(f"{ret[a][i]:.1f}" for a in arms) + " |")
L.append("| **Mean ± std** | " + " | ".join(f"**{ret[a].mean():.1f}** ± {ret[a].std():.1f}" for a in arms) + " |")
L += ["", "## Paired differences (same reset seed)", "", "| Comparison | Per seed | Mean | Seeds better |", "|---|---|---|---|"]
for x, y in [("cem", "actor"), ("guided", "actor"), ("guided", "cem")]:
    if x in ret and y in ret:
        d = ret[x] - ret[y]
        L.append(f"| {names[x]} − {names[y]} | " + ", ".join(f"{v:+.1f}" for v in d) +
                 f" | {d.mean():+.1f} | {(d > 0).sum()}/{len(d)} |")
L += ["", "## Seconds per real decision (action selection incl. planning; env step excluded)", "",
      "| Controller | Median | p95 | Decisions |", "|---|---|---|---|"]
for a in arms:
    L.append(f"| {names[a]} | {np.median(lat[a]):.4f} | {np.percentile(lat[a], 95):.4f} | {len(lat[a])} |")
if "guided" in arms:
    recs = [r for s in seeds for r in ep["guided", s]["plan_records"]]
    L += ["", "## Actor-guided CEM internals", "",
          f"- Actor sequence selected as the executed plan: {np.mean([r['best_is_actor_seq'] for r in recs]):.1%} of decisions",
          f"- Actor sequence rank among the 32 first-iteration candidates (0 = best): median "
          f"{np.median([r['actor_seq_rank'] for r in recs]):.0f}",
          f"- Best plan from iteration 2: {np.mean([r['best_iter'] == 1 for r in recs]):.1%} of decisions"]
for a in ("cem", "guided"):
    if a in arms:
        recs = [r for s in seeds for r in ep[a, s]["plan_records"]]
        L.append(f"- {names[a]}: mean planned score {np.mean([r['best_score'] for r in recs]):.2f}")
if all(ep[a, s].get("locomotion", {}).get("speed") for a in arms for s in seeds):
    L += ["", "## Locomotion (real MuJoCo state after each decision)", "",
          "Upright = torso height ≥ 1.2 (walker stand height) and torso_upright ≥ 0.9. "
          "Walking = upright and horizontal speed ≥ 1 m/s (walker-walk target speed). "
          "Second half = decisions 251–500.", "",
          "| Controller | Seed | Mean height | Mean upright | Mean speed (m/s) | Upright | Walking | Walking, 2nd half |",
          "|---|---|---|---|---|---|---|---|"]
    for a in arms:
        for s in seeds:
            loc = {k: np.array(v) for k, v in ep[a, s]["locomotion"].items()}
            up = (loc["torso_height"] >= 1.2) & (loc["torso_upright"] >= 0.9)
            walking = up & (loc["speed"] >= 1.0)
            half = len(walking) // 2
            L.append(f"| {names[a]} | {s} | {loc['torso_height'].mean():.2f} | {loc['torso_upright'].mean():.2f} | "
                     f"{loc['speed'].mean():.2f} | {up.mean():.0%} | {walking.mean():.0%} | {walking[half:].mean():.0%} |")
L += ["", "## Actor-only parity", ""]
ex = summary.get("existing_evaluator")
if ex:
    L.append("| Seed | This harness | Existing evaluator | Logged at epoch 240 |" if args.recorded else
             "| Seed | This harness | Existing evaluator |")
    L.append("|---|---|---|---|" if args.recorded else "|---|---|---|")
    for i, s in enumerate(seeds):
        row = f"| {s} | {ret['actor'][i]:.4f} | {ex['eval_returns'][i]:.4f} |"
        if args.recorded:
            row += f" {args.recorded[i]:.4f} |"
        L.append(row)
(out / "report.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
