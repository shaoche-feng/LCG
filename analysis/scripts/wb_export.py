"""Export full W&B history + config of the seed-1 health-review runs (read-only).

Usage: python wb_export.py <out_dir> [<run_root_walk> <run_root_run>]
Writes <out_dir>/<task>/{wandb_history.csv, wandb_config.json, wandb_run.json, epochs.csv, eval_episodes.csv}.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import wandb

ENTITY = "models-national-tsing-hua-university7947"
RUNS = {
    "walker-walk": ("diamond-dmc-100k", "71q9yk9s"),
    "walker-run": ("diamond-dmc-100k", "8orwbavm"),
    "reference-h10ema5bc11033-walker-walk": ("lcg-stage3-seed1-interventions", "h10ema5bc11033"),
}
out = Path(sys.argv[1])
roots = dict(zip(["walker-walk", "walker-run"], sys.argv[2:4]))
api = wandb.Api(timeout=300)

for task, (project, rid) in RUNS.items():
    d = out / task
    d.mkdir(parents=True, exist_ok=True)
    r = api.run(f"{ENTITY}/{project}/{rid}")
    rows = list(r.scan_history(page_size=5000))
    hist = pd.DataFrame(rows)
    hist = hist[[c for c in hist.columns if not c.startswith("_wandb")]]
    hist.sort_values("_step").to_csv(d / "wandb_history.csv", index=False)
    (d / "wandb_config.json").write_text(json.dumps(r.config, indent=1, sort_keys=True, default=str))
    meta = dict(id=r.id, name=r.name, project=project, entity=ENTITY, url=r.url, state=r.state,
                group=r.group, created_at=str(r.created_at), history_rows=len(hist),
                summary={k: v for k, v in r.summary.items() if not str(k).startswith("_wandb")})
    (d / "wandb_run.json").write_text(json.dumps(meta, indent=1, default=str))
    print(task, rid, len(hist), "rows", len(hist.columns), "cols", flush=True)

    root = roots.get(task)
    if root:
        ep = [json.loads(l) for l in open(Path(root) / "pmpo_diagnostic" / "epochs.jsonl")]
        flat = pd.DataFrame([{k: v for k, v in e.items() if not isinstance(v, list)} for e in ep])
        flat.to_csv(d / "epochs.csv", index=False)
        eps = []
        for e in ep:
            for s, ret, ln in zip(e["evaluation_seeds"], e["eval_returns"], e["eval_lengths"]):
                eps.append(dict(epoch=e["epoch"], real_training_steps=e["real_training_steps"],
                                global_pmpo_update=e["global_pmpo_update"], eval_seed=s, eval_return=ret,
                                eval_length=ln))
        pd.DataFrame(eps).to_csv(d / "eval_episodes.csv", index=False)
        print(task, "epochs", len(ep), flush=True)
