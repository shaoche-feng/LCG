"""List metric keys of the seed-1 runs and locate the historical reference run (read-only W&B API)."""
import json
import sys

import wandb

ENTITY = "models-national-tsing-hua-university7947"
api = wandb.Api(timeout=120)

for rid in ["71q9yk9s", "8orwbavm"]:
    r = api.run(f"{ENTITY}/diamond-dmc-100k/{rid}")
    print("==", rid, r.name, r.state, r.url)
    keys = sorted(k for k in r.summary.keys())
    print(len(keys), "summary keys")
    for k in keys:
        print("  ", k)

# Historical reference: search projects for a run whose name/id contains the tag.
tag = "h10ema5bc11033"
for p in api.projects(ENTITY):
    try:
        for r in api.runs(f"{ENTITY}/{p.name}", filters={"$or": [{"display_name": {"$regex": tag}}, {"name": {"$regex": tag}}]}):
            print("HIST", p.name, r.id, r.name, r.state, r.url)
    except Exception as e:  # noqa: BLE001
        print("skip", p.name, e, file=sys.stderr)
