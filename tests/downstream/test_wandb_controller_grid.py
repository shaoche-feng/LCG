"""scripts/wandb_controller_grid.py: cells from the saved config, extra/skipped runs, the CSV, no W&B in a dry run."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("wandb_controller_grid", ROOT / "scripts/wandb_controller_grid.py")
grid = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(grid)


def make_run(root, label, name, group, task, *, refresh=500, entropy=0.05, horizon=10, fixed_prior=None,
             policy_env="imagination", divisor=20.0, steps=10000, ds=0, returns=None, evaluate=True,
             other_run=False):
    run = root / label / name / group / "seed_0/downstream/steps_100000" / task / f"seed_{ds}"
    run.mkdir(parents=True)
    actor_critic = dict(actor_objective="advantage_weighted", advantage_weight_cap=5.0, gamma=0.985, lambda_=0.95,
                        beta_kl=0.3, max_grad_norm=10.0, entropy_coef=entropy, prior_refresh_interval=refresh)
    if fixed_prior is not None:
        actor_critic["fixed_prior"] = fixed_prior
    cfg = dict(env=dict(train=dict(domain_name=group.split("-")[0])), agent=dict(actor_critic=actor_critic),
               downstream=dict(task_name=task, seed=ds, policy_env=policy_env), world_model_env=dict(horizon=horizon),
               rew_end_model=dict(training=dict(steps=5000)),
               actor_critic=dict(training=dict(steps=steps, reward_divisor=divisor,
                                               actor_init=f"outputs/{label}/{group}/seed_0/checkpoints/state.pt",
                                               actor_init_other_run=other_run)))
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    (run / "wandb_run.json").write_text(json.dumps(dict(id="abc123", project=f"control-tuning-{group}-{task}")))
    if evaluate:
        returns = returns or [float(i) for i in range(30)]
        report = dict(seeds=list(range(3001, 3031)), max_steps=500, policy="deterministic (tanh(mu))",
                      episodes=[dict(seed=3001 + i, episode_return=r, length=500) for i, r in enumerate(returns)])
        (run / "evaluations").mkdir()
        (run / "evaluations/eval_x.json").write_text(json.dumps(report))
    return run


def test_dry_run_classifies_cells_from_the_config_and_writes_the_csv(tmp_path, monkeypatch, capsys):
    root = tmp_path / "tuning"
    # Grid cells under old and new names, an extra horizon, a running cell, acrobot's fixed prior, a second seed.
    make_run(root, "plan2explore", "advantage_weighted_div20_refresh500_entropy0p05_p2e_init", "hopper", "stand",
             returns=[100.0] * 15 + [300.0] * 15)
    make_run(root, "lcg-predictor-div5000", "walker_r100_e0p01", "walker", "walk", refresh=100, entropy=0.01)
    make_run(root, "plan2explore", "x_horizon5_walker", "walker", "stand", horizon=5)
    make_run(root, "laplace-ensemble", "y", "cartpole-balance", "balance_sparse", refresh=100, entropy=0.1,
             evaluate=False)
    make_run(root, "plan2explore", "z", "acrobot", "swingup", entropy=0.01, fixed_prior=True)
    make_run(root, "plan2explore", "z", "acrobot", "swingup_sparse", entropy=0.01, fixed_prior=True, ds=1)
    # Not grid runs: real environment, sign-only divisor 1, 20,000 updates, a cell outside acrobot's grid.
    make_run(root, "plan2explore", "real", "walker", "stand", policy_env="real")
    make_run(root, "plan2explore", "div1", "hopper", "stand", divisor=1.0)
    make_run(root, "plan2explore", "steps20000", "hopper", "hop", steps=20000)
    make_run(root, "plan2explore", "acro_e005", "acrobot", "swingup", entropy=0.05)
    make_run(root, "laplace-ensemble", "swap", "hopper", "stand", other_run=True)  # actor x world-model swap

    monkeypatch.setitem(sys.modules, "wandb", None)  # a dry run never imports wandb
    csv_path = tmp_path / "summary.csv"
    grid.main(["--root", str(root), "--source", "testhost", "--csv", str(csv_path)])
    out = capsys.readouterr().out

    rows = {(r["task"], r["run_name"]): r for r in csv.DictReader(csv_path.open())}
    assert set(rows) == {("hopper-stand", "p2e-r500_e0p05"), ("walker-walk", "lcgp-div5000-r100_e0p01"),
                         ("walker-stand", "p2e-r500_e0p05_h5"), ("cartpole-balance_sparse", "laplace-r100_e0p1"),
                         ("acrobot-swingup", "p2e-fixedprior_e0p01"),
                         ("acrobot-swingup_sparse", "p2e-fixedprior_e0p01-ds1")}
    hopper = rows[("hopper-stand", "p2e-r500_e0p05")]
    assert (hopper["tag"], hopper["status"], float(hopper["eval_mean"]), float(hopper["frac_gt_200"])) == \
        ("grid", "finished", 200.0, 0.5)
    assert hopper["config_name"] == "advantage_weighted_div20_refresh500_entropy0p05_p2e_init"
    assert hopper["source"].startswith("testhost:") and hopper["wandb_id"] == "abc123"
    assert rows[("walker-stand", "p2e-r500_e0p05_h5")]["tag"] == "extra"
    assert rows[("cartpole-balance_sparse", "laplace-r100_e0p1")]["status"] == "no evaluation yet"
    skipped = out.split("Skipped (not grid runs): ")[1].splitlines()[0]
    assert all(reason in skipped for reason in ("1 real environment", "1 cell not in the grid",
                                                "1 actor_critic.training.reward_divisor=1.0",
                                                "1 actor_critic.training.steps=20000",
                                                "1 another method's actor"))
    assert "6 grid / extra runs, 5 skipped" in out


def test_same_cell_twice_on_one_host_is_marked_duplicate(tmp_path):
    root = tmp_path / "tuning"
    make_run(root, "plan2explore", "old_name", "hopper", "stand")
    make_run(root, "plan2explore", "hopper_r500_e0p05", "hopper", "stand")
    rows, _ = grid.collect(root, "h")
    assert [r["status"] for r in rows] == ["duplicate (2 runs on this host)"] * 2
    assert grid.run_id(rows[0]) == grid.run_id(rows[1]) and grid.run_id(rows[0]).startswith("cg-")
