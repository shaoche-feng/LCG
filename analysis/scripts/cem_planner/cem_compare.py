"""Compare a CEM-only variant against saved baseline episodes (cem_planner_eval.py outputs) on the same reset seeds.

Usage: python cem_compare.py --new <dir> --baseline <dir> [--seeds 1001 ...] [--out report.md]
Reads episode_cem_<seed>.json from --new, and episode_cem_<seed>.json / episode_actor_<seed>.json from --baseline.
Second half = decisions 251-500. Sustained walking (second half): mean speed >= 1 m/s and mean torso height >= 0.8.
"""
import argparse
import json
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--new", required=True)
p.add_argument("--baseline", required=True)
p.add_argument("--seeds", type=int, nargs="+", default=None)
p.add_argument("--out", default=None)
args = p.parse_args()
new, base = Path(args.new), Path(args.baseline)
seeds = args.seeds or sorted(int(f.stem.split("_")[-1]) for f in new.glob("episode_cem_*.json"))
new_iters = json.loads((new / "settings.json").read_text())["planner"]["iters"]
base_iters = json.loads((base / "settings.json").read_text())["planner"]["iters"]


def stats(path):
    e = json.loads(path.read_text())
    loc = {k: np.array(v) for k, v in e["locomotion"].items()}
    half = len(loc["speed"]) // 2
    h2, v2 = loc["torso_height"][half:].mean(), loc["speed"][half:].mean()
    lat = np.array(e["latency_s"])
    recs = e.get("plan_records") or []
    return dict(ret=e["return_"], height2=h2, speed2=v2, walking=bool(v2 >= 1.0 and h2 >= 0.8),
                lat_med=np.median(lat), lat_p95=np.percentile(lat, 95),
                planned=np.mean([r["best_score"] for r in recs]) if recs else None, decisions=e["decisions"])


rows = {s: {f"CEM-only, {new_iters} iterations": stats(new / f"episode_cem_{s}.json"),
            f"CEM-only, {base_iters} iterations": stats(base / f"episode_cem_{s}.json"),
            "Actor only": stats(base / f"episode_actor_{s}.json")} for s in seeds}
L = ["| Seed | Controller | Return | 2nd-half torso height | 2nd-half speed (m/s) | Walking in 2nd half | "
     "Median s/decision | p95 s/decision | Mean planned objective |", "|---|---|---|---|---|---|---|---|---|"]
for s, d in rows.items():
    for name, x in d.items():
        planned = f"{x['planned']:.2f}" if x["planned"] is not None else "—"
        L.append(f"| {s} | {name} | {x['ret']:.1f} | {x['height2']:.2f} | {x['speed2']:.2f} | "
                 f"{'yes' if x['walking'] else 'no'} | {x['lat_med']:.4f} | {x['lat_p95']:.4f} | {planned} |")
if len(seeds) > 1:
    names = list(next(iter(rows.values())))
    L += ["", "| Paired difference | Per seed | Mean |", "|---|---|---|"]
    for other in names[1:]:
        d = [rows[s][names[0]]["ret"] - rows[s][other]["ret"] for s in seeds]
        L.append(f"| {names[0]} − {other} | " + ", ".join(f"{v:+.1f}" for v in d) + f" | {np.mean(d):+.1f} |")
text = "\n".join(L) + "\n"
print(text)
if args.out:
    Path(args.out).write_text(text)
