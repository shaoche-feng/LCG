"""Stage and zip the controller_health_seed1 review package (no checkpoints, replay buffers or updates.jsonl).

Usage: python make_bundle.py <work_dir> <repo_root>
<work_dir> holds data/, results/, scripts/ and controller_health_seed1.md. Writes <work_dir>/controller_health_seed1.zip.
"""
import re
import shutil
import sys
import zipfile
from pathlib import Path

work, repo = Path(sys.argv[1]), Path(sys.argv[2])
stage = work / "bundle" / "controller_health_seed1"
if stage.parent.exists():
    shutil.rmtree(stage.parent)
stage.mkdir(parents=True)
logs = {"walker-walk": "20261112-153903-walker-walk-s1-Vmdv2b", "walker-run": "20261112-154526-walker-run-s1-rem8gc"}
ansi = re.compile(r"\x1b\[[0-9;]*m")

shutil.copy(work / "controller_health_seed1.md", stage)
shutil.copy(work / "data" / "config_diffs.txt", stage)
shutil.copy(work / "results" / "summary.json", stage)
(stage / "plots").mkdir()
for p in (work / "results").glob("*.png"):
    shutil.copy(p, stage / "plots")
(stage / "scripts").mkdir()
for p in (work / "scripts").glob("*.py"):
    if p.name != "wb_inventory.py":
        shutil.copy(p, stage / "scripts")

for task in ["walker-walk", "walker-run"]:
    d = stage / task
    d.mkdir()
    for f in ["wandb_history.csv", "wandb_run.json", "wandb_config.json", "resolved_trainer.yaml",
              "hydra_overrides.yaml", "epochs.csv", "eval_episodes.csv"]:
        shutil.copy(work / "data" / task / f, d)
    shutil.copy(work / "results" / f"epoch_metrics_{task}.csv", d / "epoch_metrics.csv")
    log = repo / "logs" / "gaussian-h10-ema" / logs[task] / "launcher.stdout.log"
    keep = []
    with open(log, errors="replace") as fh:
        for i, line in enumerate(fh):
            line = ansi.sub("", line.split("\r")[-1]).rstrip()
            if i < 5 or "wandb.ai" in line or "completed." in line or "Terminal logs" in line:
                keep.append(line)
    (d / "launch_log_excerpt.txt").write_text(f"Excerpt of {log}\n\n" + "\n".join(dict.fromkeys(keep)) + "\n")

ref = "reference-h10ema5bc11033-walker-walk"
(stage / ref).mkdir()
for f in ["wandb_run.json", "wandb_config.json"]:
    shutil.copy(work / "data" / ref / f, stage / ref)
shutil.copy(work / "results" / f"epoch_metrics_{ref}.csv", stage / ref / "epoch_metrics.csv")

out = work / "controller_health_seed1.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for p in sorted(stage.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(stage.parent))
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    for i in z.infolist():
        print(f"{i.file_size:>12} {i.compress_size:>11} {i.filename}")
print(out, out.stat().st_size)
