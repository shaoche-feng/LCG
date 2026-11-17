"""Resolve saved trainer configs and diff W&B configs of the seed-1 health-review runs (read-only).

Usage: python config_check.py <data_dir> <run_root_walk> <run_root_run>
Writes <data_dir>/<task>/resolved_trainer.yaml and <data_dir>/config_diffs.txt.
"""
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval)  # as src/main.py does for config/trainer.yaml
data = Path(sys.argv[1])
roots = {"walker-walk": Path(sys.argv[2]), "walker-run": Path(sys.argv[3])}
for task, root in roots.items():
    cfg = OmegaConf.load(root / "config" / "trainer.yaml")
    OmegaConf.resolve(cfg)
    OmegaConf.save(cfg, data / task / "resolved_trainer.yaml")
    (data / task / "hydra_overrides.yaml").write_text((root / ".hydra" / "overrides.yaml").read_text())


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        key = f"{p}.{k}" if p else k
        if isinstance(v, dict):
            out.update(flat(v, key))
        else:
            out[key] = v
    return out


cfgs = {t: flat(json.loads((data / t / "wandb_config.json").read_text()))
        for t in ["walker-walk", "walker-run", "reference-h10ema5bc11033-walker-walk"]}
lines = []
for a, b in [("walker-walk", "walker-run"), ("reference-h10ema5bc11033-walker-walk", "walker-walk")]:
    A, B = cfgs[a], cfgs[b]
    diff = [(k, A.get(k, "<missing>"), B.get(k, "<missing>")) for k in sorted(set(A) | set(B))
            if str(A.get(k, "<missing>")) != str(B.get(k, "<missing>"))]
    lines.append(f"== W&B config diff: {a} -> {b} ({len(diff)} keys differ)")
    lines += [f"  {k}: {x!r} -> {y!r}" for k, x, y in diff]
    lines.append("")
key = ["common.seed", "world_model_env.horizon", "agent.actor_critic.actor_distribution",
       "agent.actor_critic.slow_critic_coef", "agent.actor_critic.slow_critic_rate", "env.train.domain_name",
       "env.train.task_name", "agent.actor_critic.prior_refresh_interval", "agent.actor_critic.entropy_coef",
       "rew_end_model.training.seq_length", "collection.train.num_steps_total", "pmpo_diagnostic.max_epochs",
       "pmpo_diagnostic.evaluation_seeds"]
lines.append("== Key settings (W&B config)")
for t, c in cfgs.items():
    lines.append(f"  {t}: " + ", ".join(f"{k}={c.get(k, '<missing>')}" for k in key))
(data / "config_diffs.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
