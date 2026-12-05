"""Collect the method-comparison controller grid into one table and (with --log) one W&B project.

Reads the tuning runs that scripts/control_downstream.sh wrote under outputs/tuning/<LABEL>/<config name>/<group>/
seed_<es>/downstream/steps_<S>/<task>/seed_<ds>/ (config.yaml, evaluations/*.json, metrics.jsonl, wandb_run.json).
Nothing under outputs/tuning is changed. The grid is the one in docs/implement/CONTROLLER_TUNING.md ("Method-comparison
controller grid"): per domain prior_refresh_interval {100, 500} x entropy_coef {0.01, 0.05, 0.1} at horizon 10;
acrobot fixed prior, refresh 500 and refresh 100 at entropy 0.01. A run's cell is read from its saved config.yaml, not
from the folder name (earlier folders carry older names). The same cell at another horizon is kept as `extra`; runs
with any other setting (real environment, sign-only, other divisor, 20,000 updates, ...) are skipped with the reason.

    python scripts/wandb_controller_grid.py                      # dry run: print the table, write the CSV
    python scripts/wandb_controller_grid.py --log                # also create the W&B runs (project controller-grid)

Each W&B run: group = <domain>-<task>, name = <method>-<cell>[-es<N>][-ds<M>] (seeds only when not 0), tags method,
cell, domain and grid/extra; curves from metrics.jsonl (reward model and controller, every --every updates; monitoring
evaluations); summary = the final evaluation (30 episodes). Run ids are fixed by method, task, cell and seeds, so a
second --log skips the runs already in the project. Imports no trainer or environment code (CPU only).
"""
import argparse
import csv
import hashlib
import json
import socket
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

ENTROPIES = {0.01: "0p01", 0.05: "0p05", 0.1: "0p1"}
GRID_6 = [f"r{r}_e{e}" for r in (100, 500) for e in ENTROPIES.values()]
GRID = {"walker": GRID_6, "cartpole-balance": GRID_6, "cartpole-swingup": GRID_6, "hopper": GRID_6,
        "acrobot": ["fixedprior_e0p01", "r500_e0p01", "r100_e0p01"]}
TASKS = {"walker": ["stand", "walk", "run"], "cartpole-balance": ["balance", "balance_sparse"],
         "cartpole-swingup": ["swingup", "swingup_sparse"], "hopper": ["stand", "hop"],
         "acrobot": ["swingup", "swingup_sparse"]}
SHORT = {"plan2explore": "p2e", "lcg-predictor-div5000": "lcgp-div5000", "laplace-ensemble": "laplace",
         "full-ensemble": "ensemble", "lcg-data-scaled-div1000": "lcgds-div1000", "uniform": "uniform"}
# Settings every grid run shares (anything else is a different experiment and is skipped).
SHARED = {("agent", "actor_critic", "actor_objective"): "advantage_weighted",
          ("agent", "actor_critic", "advantage_weight_cap"): 5.0,
          ("agent", "actor_critic", "gamma"): 0.985, ("agent", "actor_critic", "lambda_"): 0.95,
          ("agent", "actor_critic", "beta_kl"): 0.3, ("agent", "actor_critic", "max_grad_norm"): 10.0,
          ("actor_critic", "training", "reward_divisor"): 20.0, ("actor_critic", "training", "steps"): 10000,
          ("rew_end_model", "training", "steps"): 5000}
EVAL_SEEDS = list(range(3001, 3031))
THRESHOLDS = (200, 400, 500, 600)  # strict return > t, as in downstream_analysis
REWARD_MODEL_KEYS = ("loss_rew", "predicted_reward_mean", "target_reward_mean")
CONTROLLER_KEYS = ("return_mean", "task_reward_mean", "loss_actor", "loss_value", "value_grad_norm",
                   "actor_grad_norm", "policy_entropy", "kl_prior", "value_mean")
CSV_COLUMNS = ["task", "group", "method", "label", "cell", "tag", "horizon", "exploration_seed", "adaptation_seed",
               "eval_mean", "eval_std", "eval_median", "eval_min", "eval_max", "frac_gt_0",
               *[f"frac_gt_{t}" for t in THRESHOLDS], "episodes", "config_name", "source", "wandb_project",
               "wandb_id", "run_name", "status"]


def select(cfg: Dict[str, Any], keys: Tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if not isinstance(cfg, dict) or key not in cfg:
            return default
        cfg = cfg[key]
    return cfg


def classify(cfg: Dict[str, Any], group: str) -> Tuple[Optional[str], Optional[str], int, str]:
    """(cell, tag, horizon, reason): tag 'grid' or 'extra'; cell None with the reason when the run is not a grid cell."""
    horizon = int(select(cfg, ("world_model_env", "horizon"), 10))
    if select(cfg, ("downstream", "policy_env"), "imagination") != "imagination":
        return None, None, horizon, "real environment"
    for keys, value in SHARED.items():
        got = select(cfg, keys)
        if got != value:
            return None, None, horizon, f"{'.'.join(keys)}={got!r} (grid: {value!r})"
    if not select(cfg, ("actor_critic", "training", "actor_init")):
        return None, None, horizon, "no exploration-actor initialization"
    if select(cfg, ("actor_critic", "training", "actor_init_other_run"), False):
        return None, None, horizon, "another method's actor (actor x world-model swap)"
    entropy = select(cfg, ("agent", "actor_critic", "entropy_coef"))
    if entropy not in ENTROPIES:
        return None, None, horizon, f"entropy_coef={entropy!r}"
    if select(cfg, ("agent", "actor_critic", "fixed_prior"), False):
        cell = f"fixedprior_e{ENTROPIES[entropy]}"
    else:
        cell = f"r{select(cfg, ('agent', 'actor_critic', 'prior_refresh_interval'))}_e{ENTROPIES[entropy]}"
    if cell not in GRID.get(group, []):
        return None, None, horizon, f"cell {cell} is not in the {group} grid"
    return cell, ("grid" if horizon == 10 else "extra"), horizon, ""


def standard_evaluation(run_dir: Path) -> Tuple[Optional[Dict[str, Any]], str]:
    """The run's one final evaluation under the standard protocol (seeds 3001-3030, 500 steps, deterministic)."""
    found = []
    for path in sorted((run_dir / "evaluations").glob("*.json")):
        report = json.loads(path.read_text())
        if (report.get("seeds") == EVAL_SEEDS and report.get("max_steps") == 500
                and str(report.get("policy", "")).startswith("deterministic")):
            found.append(report)
    if not found:
        return None, "no evaluation yet"
    if len(found) > 1:
        return None, f"{len(found)} standard evaluations (ambiguous)"
    return found[0], ""


def evaluation_stats(report: Dict[str, Any]) -> Dict[str, Any]:
    returns = [episode["episode_return"] for episode in report["episodes"]]
    stats = dict(eval_mean=statistics.mean(returns), eval_std=statistics.stdev(returns) if len(returns) > 1 else 0.0,
                 eval_median=statistics.median(returns), eval_min=min(returns), eval_max=max(returns),
                 frac_gt_0=sum(r > 0 for r in returns) / len(returns), episodes=len(returns))
    stats.update({f"frac_gt_{t}": sum(r > t for r in returns) / len(returns) for t in THRESHOLDS})
    return stats


def run_name(method: str, cell: str, horizon: int, es: int, ds: int) -> str:
    name = f"{method}-{cell}" + (f"_h{horizon}" if horizon != 10 else "")
    return name + (f"-es{es}" if es else "") + (f"-ds{ds}" if ds else "")


def collect(root: Path, source: str) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    """One row per tuning run of a grid cell (finished or not); the skipped runs with their reason."""
    rows, skipped = [], []
    for config_path in sorted(root.glob("*/*/*/seed_*/downstream/steps_*/*/seed_*/config.yaml")):
        run_dir = config_path.parent
        rel = run_dir.relative_to(root)
        label, config_name, group, es_dir, _, steps_dir, task, ds_dir = rel.parts
        if group not in GRID or task not in TASKS[group] or steps_dir != "steps_100000":
            skipped.append((str(rel), "not a grid task or milestone"))
            continue
        cfg = yaml.safe_load(config_path.read_text())
        cell, tag, horizon, reason = classify(cfg, group)
        if cell is None:
            skipped.append((str(rel), reason))
            continue
        es, ds = int(es_dir.removeprefix("seed_")), int(ds_dir.removeprefix("seed_"))
        method = SHORT.get(label, label)
        domain = select(cfg, ("env", "train", "domain_name")) or group.split("-")[0]
        identity = {}
        if (run_dir / "wandb_run.json").is_file():
            identity = json.loads((run_dir / "wandb_run.json").read_text())
        row = dict(task=f"{domain}-{task}", group=group, method=method, label=label, cell=cell, tag=tag,
                   horizon=horizon, exploration_seed=es, adaptation_seed=ds, config_name=config_name,
                   source=f"{source}:{(root / rel).as_posix()}", wandb_project=identity.get("project", ""),
                   wandb_id=identity.get("id", ""), run_name=run_name(method, cell, horizon, es, ds), run_dir=run_dir)
        report, status = standard_evaluation(run_dir)
        row["status"] = status or "finished"
        if report is not None:
            row.update(evaluation_stats(report))
            row["episode_returns"] = [(e["seed"], e["episode_return"], e.get("length")) for e in report["episodes"]]
        rows.append(row)
    # The same method, task, cell and seeds twice on this host (e.g. an old-named and a new-named folder): ambiguous.
    keys: Dict[Tuple, List[Dict[str, Any]]] = {}
    for row in rows:
        keys.setdefault((row["label"], row["task"], row["run_name"]), []).append(row)
    for same in keys.values():
        if len(same) > 1:
            for row in same:
                row["status"] = f"duplicate ({len(same)} runs on this host)"
    return rows, skipped


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})


def print_report(rows: List[Dict[str, Any]], skipped: List[Tuple[str, str]], source: str, csv_path: Path) -> None:
    print(f"controller-grid: {source}, {len(rows)} grid / extra runs, {len(skipped)} skipped")
    print(f"{'task':25s}{'method':15s}{'cell':18s}{'tag':6s}{'mean':>8s}{'std':>7s}{'>0':>6s}  status / config name")
    for row in sorted(rows, key=lambda r: (r["task"], r["method"], r["tag"] != "grid", r["run_name"])):
        mean = f"{row['eval_mean']:8.1f}{row['eval_std']:7.0f}{row['frac_gt_0']:6.2f}" if "eval_mean" in row \
            else f"{'':21s}"
        note = row["config_name"] if row["status"] == "finished" else f"{row['status']}: {row['config_name']}"
        cell = row["cell"] + (f"_h{row['horizon']}" if row["horizon"] != 10 else "")
        seeds = (f" es{row['exploration_seed']}" if row["exploration_seed"] else "") + \
                (f" ds{row['adaptation_seed']}" if row["adaptation_seed"] else "")
        print(f"{row['task']:25s}{row['method']:15s}{cell + seeds:18s}{row['tag']:6s}{mean}  {note}")
    methods = sorted({r["method"] for r in rows})
    print("\nGrid coverage (grid cells with a final evaluation / cells in the grid):")
    print(f"{'task':25s}" + "".join(f"{m:>15s}" for m in methods))
    for group, tasks in TASKS.items():
        for task in tasks:
            domain = "cartpole" if group.startswith("cartpole") else group
            name = f"{domain}-{task}"
            cells = []
            for method in methods:
                done = {r["cell"] for r in rows if r["task"] == name and r["method"] == method and r["tag"] == "grid"
                        and r["status"] == "finished" and r["adaptation_seed"] == 0}
                cells.append(f"{len(done)}/{len(GRID[group])}")
            print(f"{name:25s}" + "".join(f"{c:>15s}" for c in cells))
    reasons: Dict[str, int] = {}
    for _, reason in skipped:
        kind = "cell not in the grid" if reason.startswith("cell ") else reason.split(" (")[0]
        reasons[kind] = reasons.get(kind, 0) + 1
    print("\nSkipped (not grid runs): " + ", ".join(f"{n} {reason}" for reason, n in sorted(reasons.items())))
    print(f"CSV: {csv_path}")


def run_id(row: Dict[str, Any]) -> str:
    key = "|".join(str(row[k]) for k in ("label", "task", "cell", "horizon", "exploration_seed", "adaptation_seed"))
    return "cg-" + hashlib.sha1(key.encode()).hexdigest()[:16]


def log_runs(rows: List[Dict[str, Any]], project: str, entity: Optional[str], every: int) -> None:
    import wandb  # only for --log

    api = wandb.Api()
    entity = entity or api.default_entity
    created = existing = 0
    for row in rows:
        if row["status"] != "finished":
            continue
        rid = run_id(row)
        try:
            api.run(f"{entity}/{project}/{rid}")
            existing += 1
            continue
        except Exception:  # not in the project yet
            pass
        config = {k: row[k] for k in ("task", "group", "method", "label", "cell", "tag", "horizon", "exploration_seed",
                                      "adaptation_seed", "config_name", "source")}
        config.update(original_wandb_project=row["wandb_project"], original_wandb_id=row["wandb_id"],
                      milestone_steps=100000)
        cfg = yaml.safe_load((row["run_dir"] / "config.yaml").read_text())
        config.update(refresh=select(cfg, ("agent", "actor_critic", "prior_refresh_interval")),
                      entropy=select(cfg, ("agent", "actor_critic", "entropy_coef")),
                      fixed_prior=bool(select(cfg, ("agent", "actor_critic", "fixed_prior"), False)))
        run = wandb.init(project=project, entity=entity, id=rid, name=row["run_name"], group=row["task"],
                         tags=[row["method"], row["cell"], row["group"].split("-")[0], row["tag"]], config=config,
                         job_type="controller-grid", resume="never")
        run.define_metric("reward_model/update")
        run.define_metric("reward_model/*", step_metric="reward_model/update")
        run.define_metric("controller/update")
        run.define_metric("controller/*", step_metric="controller/update")
        run.define_metric("train_eval/*", step_metric="controller/update")
        metrics = row["run_dir"] / "metrics.jsonl"
        for line in (metrics.open() if metrics.is_file() else []):
            m = json.loads(line)
            update = m.get("update")
            if m.get("phase") == "rew_end_model" and update is not None and update % every == 0:
                run.log({"reward_model/update": update,
                         **{f"reward_model/{k}": m[k] for k in REWARD_MODEL_KEYS if k in m}})
            elif m.get("phase") == "actor_critic" and update is not None:
                if update % every == 0:
                    run.log({"controller/update": update,
                             **{f"controller/{k}": m[k] for k in CONTROLLER_KEYS if k in m}})
                if "train_eval/return_mean" in m:
                    run.log({"controller/update": update, "train_eval/return_mean": m["train_eval/return_mean"],
                             "train_eval/return_std": m.get("train_eval/return_std")})
        run.summary.update({f"eval/{k.removeprefix('eval_')}": row[k] for k in row
                            if k.startswith("eval_") or k.startswith("frac_gt_")})
        run.summary["eval/episodes"] = row["episodes"]
        run.log({"eval/episode_returns": wandb.Table(columns=["seed", "return", "length"],
                                                    data=[list(e) for e in row["episode_returns"]])})
        run.finish()
        created += 1
    print(f"W&B {entity}/{project}: created {created} runs, {existing} already there")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "outputs/tuning")
    parser.add_argument("--source", default=socket.gethostname(), help="host name recorded in the source column")
    parser.add_argument("--csv", type=Path, default=None,
                        help="default: outputs/controller_grid/summary_<source>.csv")
    parser.add_argument("--log", action="store_true", help="create the W&B runs (default: dry run)")
    parser.add_argument("--project", default="controller-grid")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--every", type=int, default=10, help="log every N-th training update")
    args = parser.parse_args(argv)
    csv_path = args.csv or REPO_ROOT / "outputs/controller_grid" / f"summary_{args.source}.csv"
    rows, skipped = collect(args.root, args.source)
    write_csv(rows, csv_path)
    print_report(rows, skipped, args.source, csv_path)
    if args.log:
        log_runs(rows, args.project, args.entity, args.every)


if __name__ == "__main__":
    main(sys.argv[1:])
