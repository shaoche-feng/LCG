"""Compact report.md for the TD-MPC2 reference rollout fidelity results (reads the assembled CSVs)."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
TASKS = ["cartpole-balance", "cartpole-balance-sparse", "cartpole-swingup", "cartpole-swingup-sparse",
         "walker-stand", "walker-walk", "walker-run", "hopper-stand", "hopper-hop"]
M = ["uniform", "lcg", "laplace-ensemble", "full-ensemble", "plan2explore"]
LAB = {"uniform": "Uniform", "lcg": "LCG", "laplace-ensemble": "Laplace", "full-ensemble": "Full ens.", "plan2explore": "P2E"}
fe = defaultdict(dict)
for r in csv.DictReader((root / "frame_error_by_horizon.csv").open()):
    fe[(r["task"], r["phase"], r["method"])][int(r["k"])] = float(r["frame_mse"])
pc = [r for r in csv.DictReader((root / "per_clip.csv").open())]
ref = lambda t: json.loads((root / "reference" / t / "summary.json").read_text())
clips = lambda t: json.loads((root / "reference" / t / "clips.json").read_text())

VISIBLE = {
    "cartpole-balance": "Pole stays up for every model. By k=10 Full ens. tilts the pole left and P2E tilts it right in most clips (the start of a fall); Uniform, LCG and Laplace match the real pole.",
    "cartpole-balance-sparse": "Same picture: P2E's pole leans right in most clips by k=10 and its reward head drops on those frames (sum 15.0 starting, 16.9 sustained, vs 19.8 on real frames). Full ens. leans slightly.",
    "cartpole-swingup": "All models follow the end of the swing-up. Uniform draws a bent, non-physical pole in all 4 starting clips; P2E's pole leans off vertical in the sustained clips.",
    "cartpole-swingup-sparse": "LCG's pole leans the wrong way in the starting clips; Uniform again bends the pole. Laplace, Full ens. and P2E match the real pole.",
    "walker-stand": "Starting clips (walker getting up): most models leave the walker on the ground while the real one rises. Sustained: Uniform and Full ens. fold the standing walker over in all 4 clips; LCG, Laplace and P2E keep it upright.",
    "walker-walk": "The real walker walks upright in all 8 clips; within 10 decisions nearly every model collapses or kneels. Laplace and P2E keep it partly upright in a few clips.",
    "walker-run": "Laplace keeps the runner upright in most clips and LCG in some; Uniform, Full ens. and P2E mostly fall (Uniform smears the body in one clip).",
    "hopper-stand": "Starting clips: the real hopper stands up from lying; all five models keep it lying down (none imagines the recovery). Sustained: every model keeps it standing.",
    "hopper-hop": "Starting: only Laplace gets the hopper partly up; the others keep it flat. Sustained: Laplace, Full ens. and P2E keep it upright; Uniform and LCG fold it in some clips.",
}

L = ["# TD-MPC2 reference rollout fidelity of the five reward-free world models", "",
     "Matched-start, open-loop test of the frozen 100k pilot world models on task-relevant behaviour. Official pretrained "
     "TD-MPC2 5M single-task controllers produced real reference trajectories; every model got the same real 4-frame history "
     "and replayed the same 10 recorded actions, feeding back its own predicted frames. Diffusion noise is identical across "
     "methods. Full tables: `report_data.md`; one row per method × clip × head: `per_clip.csv` (mean over 3 noise seeds) and "
     "`per_clip_noise_seeds.csv`; videos: `videos/<clip>.gif` (real | Uniform | LCG | Laplace | Full ens. | P2E, noise seed 0); "
     "k=10 contact sheets: `contact/`.", "",
     "## Main findings", "",
     "- **Cartpole is easy for every model.** Frame error stays tiny (MSE ≤ 0.007 at k=10) and the pole keeps its state. Visible slips are small tilts: Full ens. and P2E start tipping a balanced pole by k=10; Uniform draws a bent pole during swing-up.",
     "- **Walker and Hopper are where the models fail.** Walker error is about 100× Cartpole's from the first step (k=1 MSE 0.02–0.04), and the typical failure is the body collapsing: a walking or running walker falls within 10 decisions for most models, and no model imagines a fallen walker or hopper getting up.",
     "- **No method is best everywhere.** Laplace has the lowest k=10 error in 6 of 18 task × phase rows and most often keeps the runner and the hopper upright. LCG, Laplace and P2E hold a standing walker; Uniform and Full ens. fold it.",
     "- **Pixel error alone does not rank the models.** Uniform has the lowest k=10 MSE on the walker-walk and walker-run sustained clips although its walker visibly collapses there: MSE favours blurred, averaged frames. Read the error table together with the visible failures and the reward heads.",
     "- **Reward heads: two different problems.**",
     "  - Balance, swingup (except Uniform's), walker-stand and hopper-stand heads are accurate on real frames (10-step sums mostly within ~1–2 of the truth); their error comes from the imagined frames (e.g. hopper-stand starting: ≈10 on real frames, ≈0 on imagined for every model, because no model stands the hopper up).",
     "  - walker-walk, walker-run and hopper-hop heads already struggle on real frames (walker-run: 4–7 vs a true 15–18; hopper-hop: ≈0–4 vs 7–12): TD-MPC2's gaits are outside what the heads learned from exploration data. Imagined frames lower the estimate further.",
     "  - Swingup-sparse heads miss on real frames for most methods: Uniform ≈0.3 (true 11–20), LCG 5.6 on the starting clips (true 11), Laplace and Full ens. ≈13.5 on the sustained clips (true 20); only P2E is close (19.0). Uniform's swingup head also reads 13 for a true 20.",
     "  - Imagined frames can also raise an estimate: Laplace's hopper-hop head gives 0.2 on real but 6.4 on imagined sustained clips, without the hop being imagined better (true 12).",
     "",
     "## Real vs imagined frame error by horizon", "",
     "MSE between predicted and real frame ([-1, 1] pixel units), mean over the task's 4 clips of that phase × 3 noise seeds, shown as k=1 / k=5 / k=10. Bold: lowest k=10 of the row.", "",
     "| task | phase | " + " | ".join(LAB[m] for m in M) + " |", "| --- | --- |" + " --- |" * len(M)]
wins = defaultdict(int)
for t in TASKS:
    for ph in ("starting", "sustained"):
        k10 = {m: fe[(t, ph, m)][10] for m in M}
        best = min(k10, key=k10.get)
        wins[best] += 1
        cells = []
        for m in M:
            s = f"{fe[(t, ph, m)][1]:.4f} / {fe[(t, ph, m)][5]:.4f} / {fe[(t, ph, m)][10]:.4f}"
            cells.append(f"**{s}**" if m == best else s)
        L.append(f"| {t} | {ph} | " + " | ".join(cells) + " |")
L += ["", "Lowest k=10 error (of 18 task × phase rows): " + ", ".join(f"{LAB[m]} {wins[m]}" for m in M) + ".", "",
      "Cartpole MSE is small because most of the frame is static background; compare methods within a row.", "",
      "## Task-relevant failures visible in the clips (k=10 frames, noise seed 0)", "",
      "| task | what the models do |", "| --- | --- |"]
for t in TASKS:
    L.append(f"| {t} | {VISIBLE[t]} |")
L += ["", "## Reward heads: real vs imagined frames", "",
      "Each method's own downstream-pilot reward head for the reference task, same history and action alignment. "
      "Cells: 10-step sum on real frames / on imagined frames (true sum in column 3; mean over clips and noise seeds). "
      "Per-step MAE on real and imagined frames and the other tasks' heads are in `report_data.md` and `per_clip.csv`.", "",
      "| task | phase | true | " + " | ".join(LAB[m] for m in M) + " |", "| --- | --- | --- |" + " --- |" * len(M)]
for t in TASKS:
    head = ref(t)["reference_task"]
    for ph in ("starting", "sustained"):
        rs = {m: [r for r in pc if r["reference_task"] == t and r["phase"] == ph and r["method"] == m and r["head"] == head] for m in M}
        true = np.mean([float(r["true_sum"]) for r in rs[M[0]]])
        L.append(f"| {t} | {ph} | {true:.1f} | " + " | ".join(
            f"{np.mean([float(r['real_pred_sum']) for r in rs[m]]):.1f} / {np.mean([float(r['imag_pred_sum']) for r in rs[m]]):.1f}"
            for m in M) + " |")
L += ["", "## Reference controllers", "",
      "Official TD-MPC2 5M single-task checkpoints (Hugging Face `nicklashansen/tdmpc2`, `dmcontrol/`), official code at commit "
      "332f19e, planning with `eval_mode=True`, state observations from TD-MPC2's own env. The pilot env (64×64 RGB, camera 0, "
      "action repeat 2, label tasks) ran in lockstep: identical physics state at every step, rewards equal to float32 rounding. "
      "Replaying the recorded actions in a fresh pilot env reproduced every frame and reward, and re-rendering saved states "
      "reproduced the frames (all 36 episodes).", "",
      "| task | checkpoint | return per reset seed (1001–1004) |", "| --- | --- | --- |"]
for t in TASKS:
    s = ref(t)
    L.append(f"| {t} | `{Path(s['checkpoint']).name}` | " + ", ".join(f"{e['reference_return']:.0f}" for e in s["episodes"]) + " |")
L += ["", "No reference controller performed poorly once the checkpoint choice below was fixed, so no task is flagged.", "",
      "**Checkpoint choice.** Some released files (cartpole-balance-1/2, cartpole-swingup-1, cartpole-swingup-sparse-1/2) use an older layer layout that the official loader cannot read. A key-renaming conversion loaded them but gave a broken controller (cartpole-swingup-1: return 263; swingup-sparse-1: 0; the same task's native-layout seeds score 882). Those results were discarded, and each task uses the lowest training seed whose checkpoint the official code loads unchanged.", "",
      "## Clips", "",
      "Rule (from the reference task's true per-decision reward r, max 2): level L = median r over decisions 250–499; threshold 0.8·L; onset t* = first decision with r ≥ threshold. **Starting** clip: decisions [max(3, t*−5), +10) (covers the onset; from the reset when t* ≤ 3). **Sustained** clip: first 10-decision window starting at ≥ max(250, t*+20) with every r ≥ threshold. History: real frames t0−3..t0 and actions t0−3..t0−1. 2 clips × 4 seeds per task, 72 clips in all; every seed had both clips. Timestamps per clip are in `report_data.md` (t0 in decisions and env steps).", "",
      "Note: walker-stand seed 1002's starting clip begins at the reset and its true reward drops from 1.8 to 0.7 inside the clip (the walker sags before standing).", "",
      "## Reproducibility", "",
      "- Denoiser: each pilot run's `milestones/steps_100000`, member `initialization.member_index` = 0 of its downstream pilot, loaded with the pilot's `load_milestone` (checksums verified); its sha256 matches the downstream summary's `member_sha256`. Paths and hashes per method: `models/<method>/<run>/settings.json`.",
      "- Sampler (downstream pilot `world_model_env.diffusion_sampler`): Euler (order 1), 3 denoising steps, σ 0.002–5, ρ 7, s_churn 0. Initial noise for noise seed s ∈ {0, 1, 2}: `torch.Generator(cuda).manual_seed(1000·s + 7)`, 10 draws of (3, 64, 64), the same for every method and clip.",
      "- Reward heads: `<run>/downstream_pilot_*/steps_100000/<task>/seed_0/rew_end_model.pt` (sha256 in settings.json), burned in on the history's 3 real transitions as WorldModelEnv does.",
      "- Runs: Uniform, Full ens. and P2E on kingplus0; LCG and Laplace on datalab-king1 (identical scripts and reference files, sha256-checked). Sources were only read.",
      "- Code: `LCG-cem-planner/analysis/scripts/tdmpc2_reference/` (uncommitted, on base commit 2c69ab7); reward-free repo 590b997; TD-MPC2 official repo 332f19e with tensordict 0.8.3 in a separate folder (`~/scfeng/tdmpc2_deps`); checkpoints and SHA256SUMS in `~/scfeng/tdmpc2_checkpoints/dmcontrol/` on kingplus0.", ""]
(root / "report.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L[:60]))
