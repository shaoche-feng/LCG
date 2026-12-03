# AGENTS.md

Instructions for Codex, Claude Code and other coding agents working on this reward-free experiment repository.

Updated: 2026-11-05, branch `lcg-reward-scaling`: production configuration layout (shared settings, domain-free method presets, launcher-set domain/seed/device/output/W&B), 20 saved and ten adapted milestones, downstream budgets. This identifies the snapshot the guide was checked against; inspect the actual checkout before claiming its current commit or status.

## Project and authority

This project studies task-agnostic exploration with DIAMOND-style diffusion world models, followed by task-specific adaptation using a frozen milestone and its fixed replay. The main scientific comparison is downstream task performance across exploration methods and data budgets.

- The user’s current instructions take precedence over this guide.
- Inspect the actual checkout, resolved configuration and current code before making changes. Do not assume an old server path or worktree is the active repository.
- Treat saved configurations and executable code as the description of existing behavior. Design documents describe intent; the notes record implementation changes and limitations. Report contradictions instead of silently choosing a historical description.
- Historical Stage 3 Beta/H15 experiments are context, not this repository’s current controller specification. Do not copy their settings or results into the reward-free experiment as defaults.
- Current software implementation and bounded validation are complete. Selected: the 100k schedule and milestones under "Environment and schedules", the method settings in `config/intrinsic_reward/` (LCG: R1; the `lcg_100k` preset on branch `reward_free_experiment_analysis` selects data reward scaling, `fixed_divisor` 1000 (100 until 2026-11-30) and `data_reference_steps` 5,500, over the group's reference scaling with 32 prompts, which the 100k pilot used), and the downstream budgets (5,000 reward-predictor + 10,000 policy updates). Still open: the exploration evaluation reset seeds, the exploration-seed design, W&B identities and server-specific launch settings (see the launch checklist).

## Working rules

- Follow the existing DIAMOND code structure. Reuse appropriate modules and existing test/documentation files.
- Do not add registries, factories, helper modules, frameworks or compatibility layers without a concrete need within the requested scope.
- Keep a structural refactor separate from algorithm, configuration and training-behavior changes.
- Do not weaken checks, numerical assertions or resume comparisons merely to make tests pass.
- Preserve unrelated changes. Do not commit, push, launch long experiments, sync W&B or delete experiment data unless authorized.
- Historical outputs, copied source, logs and review evidence are immutable evidence. Do not edit them to match new code.
- Put new smoke outputs and review evidence in the worktree’s gitignored `outputs/` hierarchy. Keep as-built notes and progress in the existing documents.
- Report what was changed, what was actually tested, exit codes, limitations and whether anything remains uncommitted. Separate integration evidence from learning-quality evidence.

## Code map

```text
src/
  exploration_main.py       exploration entry point
  exploration_trainer.py    exploration orchestration
  downstream_main.py        single/folder adaptation launcher: train, resume, evaluate
  downstream_trainer.py     one-milestone adaptation, evaluation and W&B
  downstream_analysis.py    collect/compare entry point: result tables, validation and plots (imports no trainer)
  agent.py                  model construction
  utils.py                  shared utilities, progress, timing, RNG and device reporting
  pmpo_diagnostic.py         existing opt-in PMPO controller diagnostics
  intrinsic_reward/
    __init__.py             package documentation; no eager method initialization
    lcg/                    historical precision, JVP bank, scoring, scaling and lifecycle
    ensemble.py             full diffusion-ensemble training and disagreement scorer
    plan2explore.py          frozen features, predictor fitting and feature disagreement
    laplace.py              sampled-parameter disagreement using shared LCG precision
    lcg_predictor/          one MAP feature predictor on Plan2Explore features, its diagonal GGN precision and LCG score
    intrinsic_eval.py       real-episode scoring with frozen intrinsic scorers
  models/                   diffusion denoiser, reward/end predictor and PMPO controller
  data/                     replay, sampling, task-label batching, milestones and output/report identity helpers
  envs/                     real and imagined environments
  coroutines/               collectors and frame history
config/
  exploration.yaml
  downstream.yaml
  agent/pmpo_beta.yaml
  intrinsic_reward/
  experiment/
  control_tuning/           downstream controller variants, by task folder (+control_tuning=<folder>/<name>)
scripts/resume.sh
scripts/control_downstream.sh   adapt a method's milestone with a control_tuning variant (outputs/tuning/)
```

There is no separate `device_report.py`: its helpers now live in `utils.py`. Device probes run only when called, not at import time. `pmpo_diagnostic.py` stays separate because the trainer imports its opt-in diagnostic mode. The small `ensemble_disagreement` calculation remains in `envs/world_model_env.py` and is re-exported by the ensemble module; do not create an import cycle to relocate it.

## Exploration contract

One exploration run represents one method, one domain/verified compatible task group and one exploration seed. The initial group is Walker `[stand, walk, run]`.

1. Collect initial uniform actions and record all compatible task-reward columns.
2. For each collection epoch: collect more transitions, train the denoiser(s), refresh the intrinsic method, then train the exploration policy in imagination.
3. Run scheduled diagnostics and publish configured milestones. Optional training-only epochs collect no additional training transitions.

Collection precedes that epoch’s model/policy updates. Consequently, the first policy collection uses the initial policy. Do not reorder the loop during cleanup.

- Task rewards are retained in replay for later adaptation but are excluded from denoiser inputs and exploration learning. They must not affect intrinsic scores, features, predictor fitting, bootstrap choices or cache identity.
- Exploration constructs no task-reward/end predictor. Uniform random never acts with or updates the policy and constructs no intrinsic scorer.
- Full ensemble is the only method that trains multiple denoisers. The other methods train one denoiser.
- Imagined trajectories use the established horizon cutoff and bootstrap handling, not an untrained termination predictor.
- Test collection is separate from the training-data budget and must remain isolated from training RNG, modes and replay.

## Current shared controller

The implementation retains the name `PMPOBeta`, but the current configured actor is a tanh-squashed diagonal Gaussian. Do not infer its distribution from the class or filename.

| Setting | Current value/meaning |
| --- | --- |
| Actor distribution | `tanh_gaussian` |
| Policy frame stack | 4 RGB frames |
| Imagination horizon | 10 |
| Imagined policy initialization | `repeat_anchor`: repeat the last replay-prompt frame |
| World-model initialization | Preserve the real replay frames/actions; do not replace its context with repeated frames |
| Exploration actor objective | `advantage_weighted` in all five learned-method presets |
| Advantage weights | Detached; magnitude divided by its sign-group mean, capped at 5 |
| Downstream actor objective | `sign`, explicitly enforced |
| Discount / lambda | 0.985 / 0.95 |
| PMPO alpha / prior KL coefficient | 0.5 / 0.3 |
| Entropy coefficient | 0.01 |
| Prior refresh interval | 500 updates |
| EMA critic regularization coefficient / rate | 1.0 / 0.02 |
| Controller gradient clip | 10 |

The EMA critic is a regularizer, not the bootstrap target network. The online critic supplies bootstraps and advantages. Preserve the reference implementation rather than substituting a conventional target-critic algorithm.

The shared agent config’s actor objective remains sign-only (downstream's default; `agent.actor_critic.actor_objective=advantage_weighted` is also supported downstream); all five learned exploration presets override it to advantage-weighted with cap 5. Resolve the selected preset before judging actual behavior.

## Exploration methods and working settings

| Output label | Preset | Current distinguishing settings |
| --- | --- | --- |
| `uniform` | `uniform_100k` | Uniform actions throughout; denoiser only; no intrinsic reward or PMPO training |
| `lcg` | `lcg_100k` | R1 selector, candidate MC 5, chunk 32, historical reference 320 with MC 3, damping 1e-4, beta 1; data reward scaling set by the preset (`fixed_divisor` 1000, 100 until 2026-11-30; `data_reference_steps` 5,500; the group default `lcg.yaml` keeps reference scaling with 32 prompts; see `docs/implement/REWARD_SCALING.md`) |
| `full-ensemble` | `ensemble_100k` | 5 independently initialized denoisers; episode bootstrap enabled; shared diffusion noise; pixel disagreement |
| `plan2explore` | `plan2explore_100k` | One denoiser; 5 independent lightweight MLP predictors; replay-feature cache; bootstrap enabled; feature disagreement |
| `laplace-ensemble` | `laplace_100k` | One denoiser; 5 sampled R1 parameter sets; shared LCG historical precision; temperature 1; pixel disagreement |
| `lcg-predictor` | `lcg_predictor_100k` | One denoiser; Plan2Explore's features; one MAP MLP predictor (all 1,118,208 parameters); diagonal GGN-based Laplace approximation around the fitted weights (exact GGN diagonal over every replay transition); exact-trace score (no probe bank; the 5-probe JVP bank stays selectable); transactional refresh; data reward scaling (`fixed_divisor` 5000 at 5,500 steps, so 275 at 100k; 500 until 2026-11-30); implemented, tested and checked in bounded 6,000-step pilots (the 2026-11-26 one with these settings); no 100k run (`docs/implement/LCG_PREDICTOR_DESIGN.md`) |

- Configuration layout: `exploration.yaml` / `downstream.yaml` hold shared settings; `intrinsic_reward/*.yaml` hold each method's scoring settings (the production LCG and Laplace settings, including the R1 guards, live there, not in the presets); `experiment/*.yaml` are domain-free method presets; launch scripts set the domain/task group, seed, device, run folder and W&B identity. The presets set no environment, schedule, seed or W&B values.
- R1 is `unet.u_blocks.3.resblocks.0.*`, guarded as 10 tensors / 217,664 scalars for the current architecture.
- Full ensemble and Laplace compare completed sampler predictions on the uint8 grid represented as float tensors. They use population pixel variance, shared noise and one uniformly selected member per trajectory/transition for the next observation. Do not advance the world with the ensemble mean.
- Full ensemble trains the full denoiser schedule per member. Bootstrap multiplicities are fixed per episode/member. Equal PMPO update time does not imply equal total compute.
- Plan2Explore uses independent MLPs sharing frozen denoiser features, not multiple denoisers. Current layers are `unet.d_blocks.2` and `.3`, pooled to 4x4, yielding 2,048 features. Pixel sigma 0.1 plus offset noise 0.3 gives effective conditioning sigma about 0.316. Replay-only standardization, per-refresh episode bootstrap and fresh predictor fitting must remain reward-isolated. Defaults: hidden sizes `[256,256]`, Adam lr 1e-3, batch 256, 500 updates per predictor per refresh. The single denoiser generates imagined frames.
- Laplace samples `theta_hat + sqrt(T) * epsilon / sqrt(h)`. Replay-size scaling and damping are already included in the shared precision; do not apply them twice. Samples stay fixed during the epoch’s PMPO phase and each denoising chain. Preserve the stored settings label `lcg.lcg_historical_precision`; it is an identity string, not an import path.
- Temperature 1 is provisional. Extremely undertrained smoke models collapsed, while the tested first-refresh model under the actual pilot schedule retained coherent predictions. Neither observation establishes calibrated uncertainty or exploration benefit.
- The LCG predictor reuses Plan2Explore's extractor, standardization and replay cache unchanged; its tau^2 = 1 and lambda = 1, the MAP budget (Plan2Explore's per-head 500 updates) and its reward scale are provisional.
- Full ensemble, Plan2Explore and Laplace currently divide raw reward by 1.0; these are provisional scales. Raw intrinsic rewards are not comparable across methods.
- World-model compilation is enabled by default (LCG, uniform); the full-ensemble, Plan2Explore, Laplace and LCG-predictor presets disable it. Record the resolved setting in timing comparisons; do not silently align it during a refactor.

## Downstream contract

One `DownstreamTrainer` handles exactly one milestone, task, adaptation seed and selected denoiser member.

1. Validate and load the exact milestone/replay; freeze the selected denoiser.
2. Train a fresh reward predictor on the requested task’s recorded reward column.
3. Freeze the reward predictor and train a fresh PMPO policy/critic in imagination (sign-only by default).
4. Evaluate the resulting policy on the requested real task without collecting additional task-training data.

- Never restore the exploration policy or its optimizer into a fresh adaptation.
- The action-spec lookup creates one dm_control environment, reads its spec and closes it; it is never reset or stepped. Real interaction is reserved for evaluation.
- Preserve task-reward alignment, padding masks, episode final observations and recorded successors at milestone cuts.
- Folder mode processes milestones sequentially in independent child processes. Each command selects ONE task and ONE adaptation seed; do not add automatic all-task training.
- Downstream resume is at completed updates, with optimizer/scheduler/counters/RNG and source replay identity checked.
- Evaluate-only uses completed output files and must work after the source milestone/replay are moved away.

## Environment and schedules

Environment (`config/env/dm_control.yaml`): RGB 64x64, camera 0, action repeat 2, four conditioning frames, `time_limit: null`; its Walker `[stand, walk, run]` group is only the default, overridden by launch scripts. Accepted groups are `REWARD_LABEL_TASK_GROUPS` (7 groups over acrobot, cartpole ×2, hopper, humanoid, humanoid_CMU, walker); do not claim others without the compatibility evidence. The two Cartpole groups share a domain and therefore the default run folder: their launchers must set distinct `hydra.run.dir` values.

Cartpole noisy TV (`docs/implement/AlEATRORISTIC_EXPERIMENT_DESIGN.md`, implemented 2026-11-28): the Hydra group `+noisy_tv=clean|tv16|tv24` adds `env.train/test.noisy_tv` (wrapper `src/envs/cartpole_noisy_tv.py`, applied inside each real-env worker to the final rendered frame; never to imagination) and records per-frame `qpos`/`qvel` and TV membership/activation in training and test episodes. Cartpole only; without the group no wrapper is built. Milestones explored with an enabled TV are refused by downstream adaptation (not specified). Analysis: `python src/exploration_analysis.py --test noisy-tv --condition clean=<milestone> --condition tv16=... --condition tv24=...`.

The selected 100k schedule, resolved by all six method presets for every accepted task group (`config/exploration.yaml`; pinned by `tests/exploration/test_uniform_preset.py`):

| Setting | Value |
| --- | --- |
| Training environment steps | 100,000: 5,000 initial uniform steps (collected before epoch 1), then 190 epochs of 500 |
| Epochs | 190, all collecting; `training.num_final_epochs: 0` (no training-only tail) |
| Replay steps after epoch k | 5,000 + 500k: 5,500 at epoch 1, 10,000 at epoch 10, 100,000 at epoch 190 |
| Denoiser updates | 10,000 in epoch 1, then 400: 85,600 per denoiser (428,000 over the full ensemble's 5 members) |
| PMPO updates | 200 per epoch, first epoch included: 38,000 for each learned method; 0 for uniform |
| Saved milestones | `at_steps` 5,500 and 10,000, 15,000, …, 100,000 (20; epochs 1 and 10, 20, …, 190), `every_steps: null`, `keep_last: null`: all retained |
| Adapted milestones | 10k, 20k, …, 100k (`+experiment=downstream_10_milestones`, matched by manifest step count) |

Periodic test diagnostics (every 10 epochs) and the final diagnostic are extra interaction: 19 × 4 + 30 episodes. Apart from the selections listed under "Project and authority", the remaining numerical settings are current defaults, not a finalized experimental protocol. Earlier runs and notes used 50 training-only epochs (240 epochs) and 5,000-then-400 PMPO updates; those records are historical.

Downstream (`config/downstream.yaml`): a fresh reward predictor (5,000 updates) and fresh Gaussian H10 EMA-critic controller (10,000 updates; actor objective `sign` by default or `advantage_weighted`; PMPO returns use predicted reward / `actor_critic.training.reward_divisor`, default 1), batches of 32, reward-model sequence length 19, on the milestone's frozen denoiser and replay; adaptation seed 0, member 0; evaluation with deterministic actions, seeds 3001–3030, at most 500 environment steps per episode; during policy training, a monitoring evaluation every 500 updates (seeds 3001–3004, deterministic, `evaluation.during_training`; diagnostics only: RNG states and model modes restored, may change on resume, `every: null` turns it off). Exploration test diagnostics: 4 episodes every 10 epochs with reset seeds 3001–3004 (`evaluation.reset_seeds`), and a separate final 30 with reset seeds 3001–3030 (`evaluation.final_reset_seeds`).

Return convention: sum the requested task’s reward over environment steps; each step already sums action-repeat substeps. Do not divide by action repeat or silently normalize returns.

## Output formats and identity

```text
outputs/<method>/<domain>/seed_<exploration_seed>/
  config/exploration.yaml
  dataset/
  checkpoints/
  milestones/steps_<N>/{manifest.json,dataset.pt,denoiser.pt,...}
  downstream/steps_<N>/<task>/seed_<adaptation_seed>/
    config.yaml
    summary.json
    metrics.jsonl
    rew_end_model.pt
    actor_critic.pt
    evaluations/eval_<task>_policy-<hash>_protocol-<hash>.json
  result/<task>/seed_<adaptation_seed>/result.csv
outputs/comparisons/<domain>/exploration_seed_<N>/<task>/adaptation_seed_<N>/
  comparison.csv
  analysis.json
  task_return.{png,pdf}
  fraction_over_thresholds.{png,pdf}
```

- Default exploration paths come from the config’s Hydra resolver. A fixed exploration seed is required. New runs refuse existing run outputs.
- Selected nonzero denoiser members add the established member suffix to downstream/result paths. Full-ensemble milestones retain all member files. `dataset.pt` references immutable shared replay episode versions; do not duplicate the full replay per milestone.
- Configuration is YAML; generated metadata is JSON only; append-only training metrics are JSONL. Historical generated YAML metadata is deliberately unsupported and must not be automatically converted or deleted.
- Custom output-root support is pending. Existing Hydra overrides do not constitute an implemented generalized custom-root feature.
- Never choose a checkpoint, denoiser member or evaluation report by its best task score.

## Logging and analysis contracts

- Use the shared tqdm helper: elapsed/remaining time, a space before the unit, concise units and automatic rate inversion. Keep the accepted phase labels and banner layout; no blank lines between phases within an epoch, one between epochs.
- Terminal losses, PMPO diagnostics, separate timing summaries and memory are hidden. Exploration displays intrinsic training statistics and per-seed intrinsic evaluation returns. Downstream displays only the evaluation aggregate summary and saved paths, not per-seed returns.
- Do not log downstream task returns during exploration. Keep task reward columns in replay.
- Exploration diagnostics are controlled by `evaluation.should`, `evaluation.every` and `evaluation.collect_test`. Fresh/reused metadata stays in artifacts/summary, not terminal noise.
- The exploration test protocol is pinned in `config/exploration.yaml` (also in the saved configs of the 100k pilot runs): 4 periodic episodes (`collection.test.num_episodes`) with `evaluation.reset_seeds` 3001–3004, and 30 final episodes (`collection.test.num_final_episodes`) with `evaluation.final_reset_seeds` 3001–3030, one environment (`collection.test.num_envs: 1`). The trainer requires each episode count to equal its seed list's length. A null seed list draws a random seed per collection (the earlier behaviour). Extra test interactions are counted separately, including final collection.
- Preserve periodic diagnostics and one final diagnostic after exploration training. Evaluation must restore RNG and each submodule’s own mode and must not update frozen reward scaling.
- W&B debug metrics are off by default. Current Walker schemas: exploration actor_critic 43 keys (148 with debug), downstream actor_critic 39 (132 with debug), downstream reward_model 4 (8 with debug), plus configured evaluation returns. Different action dimensions change per-dimension counts.
- Exploration training curves use component update counters. Downstream: one W&B run per exploration run × task × adaptation seed × member, shared by the selected milestones (record `<run>/downstream/wandb_<task>_seed_<s>.json`; each milestone attaches in turn, adaptations stay independent); training curves on cumulative update axes with the own counters and `exploration/train_env_steps` per row; evaluations of the run's primary protocol (recorded in its shared-run record) under `eval/return_<stat>`, other protocols under `eval_protocols/protocol-<id>/return_<stat>`, against the milestone’s exploration training steps, with per-seed returns under `seed_returns/<namespace>/seed_<s>/return` (hidden charts); monitoring evaluations under `train_eval/return_<stat>` (per seed: `train_eval_seed_returns/`, hidden) on the cumulative policy-update axis, carried in that update's `metrics.jsonl` row. Summary bookkeeping (`milestones/`, `evaluations/`, `evaluation_protocols/`, `resume`, ...) is JSON text, so W&B draws no empty charts for it. Launchers use one downstream project per task group and task and pass `wandb.name`/`wandb.group` exactly. Controller tuning: `config/control_tuning/<folder>/<name>.yaml`, grouped by domain (the method-comparison grid: `walker/walker_r100_e0p01` … `acrobot/acrobot_fixedprior_e0p01`; earlier configurations under `archive/<folder>/`; file names unique across folders) (`# @package _global_`; a `control_tuning` record with name and description, plus only the changed controller settings), launched by `scripts/control_downstream.sh` (`LABEL`, `TUNING=<folder>/<name>`, `RUN_GROUPS`, optional `TASKS`, `MILESTONE_STEPS` default 100000; W&B project `control-tuning-<group>-<task>` (prefix `TUNING_PROJECT_PREFIX`), group `<domain>-<task>`, name `<method>-<cell>[-es<N>][-ds<M>]` with the short method name and the configuration name without its group prefix, e.g. `lcgp-div5000-r500_e0p05`; runs before 2026-12-03 used `<LABEL>-<name>-<group>-<task>-es<N>-ds<M>` and were renamed on W&B). It never writes into the exploration run: each configuration gets `outputs/tuning/<LABEL>/<name>/<group>/seed_<N>/` with symlinks `config` and `dataset` to the run, hard links of the selected milestones (`downstream_main.py` resolves milestone paths, so a symlinked milestone would put outputs into the original run) and its own `downstream/`; the configuration's copy `outputs/tuning/<LABEL>/<name>/control_tuning.yaml` must not change (a changed file needs a new name). Configurations run in parallel. A `control_tuning` that is not a loaded record (Hydra's plain string when `config/control_tuning/` is missing) is refused. Preserve existing W&B identities on resume/evaluate-only.
- W&B is disabled unless a launcher enables it (the presets set no W&B values). Explicitly select disabled/offline for authorized smokes when no sync is requested.
- `python src/downstream_analysis.py downstream.mode=collect` and `compare` perform CPU-only analysis. They do not train, collect data or evaluate policies. Each entry point rejects the other's modes. The analysis module must not import `downstream_trainer`, `exploration_trainer` or `envs`: with `MUJOCO_GL=egl`, importing dm_control opens the GPU devices. Definitions it shares with training live in `data/milestone.py`.
- Recompute result aggregates from episode returns. Threshold fractions use strict `return > 200/400/500/600`. Preserve individual evaluation returns and source paths.
- Reject incompatible effective training/environment/return settings and ambiguous reports. Old result fingerprints require recollection. Do not silently combine protocols or select among multiple policies under one protocol.
- Keep known missing milestones as gaps in both return and threshold plots. Store selection, hashes, protocol and missing results in `analysis.json`.
- Current comparison selects one exploration seed and one adaptation seed. Thirty evaluation seeds are episodes of one trained policy, not 30 independent training runs. Multi-training-seed aggregation and fixed analysis-candidate tooling are not implemented by the current comparison command.

## Resume and evidence

- Use `scripts/resume.sh <run_dir>` with the run’s own copied entry point, configuration and source. New runs use `src/exploration_main.py` and `config/exploration.yaml`; historical copied runs may use `main.py` and `trainer.yaml`.
- The canonical saved config is `config/exploration.yaml`, not a later relaunch’s `.hydra/` files. Hydra may rewrite its own files before rejecting an occupied directory; do not mistake those for the original run configuration.
- Preserve atomic saves, immutable milestones, checksums, task-label order, replay identity, source provenance and optimizer/RNG restoration.
- Preserve repaired-tail handling and committed-row boundaries for logging recovery. Do not duplicate W&B rows or silently hide replay mismatches.
- A finished run’s `.run_is_over` sentinel is not an invitation to delete it or force continuation. Deliberate extension requires user authorization and the documented workflow: `scripts/resume.sh` with a higher `collection.train.num_steps_total` (`ExplorationTrainer.extend_collection_budget`; whole collection epochs only, recorded as `budget_extensions`).
- Do not promise arbitrary independent GPU runs are bit-identical. Small rendering differences have been observed. Describe observed differences precisely; do not attribute a cause without evidence.

## Local environment, remote work and tests

- Local development: Windows, Conda environment `lcg`; use the project environment rather than base Python. A known local interpreter is `C:/Users/jerry/miniconda3/envs/lcg/python.exe`; verify it exists.
- Remote: `kingplus0`; a known interpreter is `/home/bigking/anaconda3/envs/lcg/bin/python`. Verify current paths and dependencies. Keep authorized server work under `~/scfeng/`.
- GPU 1 is the usual authorized device, only when idle. Check current occupancy before each authorized launch and leave other users’ processes untouched.
- On Linux, bind both compute and rendering: the project’s physical-device setting/visibility plus `MUJOCO_GL=egl` and `MUJOCO_EGL_DEVICE_ID` for the intended GPU. Verify actual placement; process `cuda:0` does not imply physical GPU 0.
- Standard tests: `python -m pytest tests -q -p no:cacheprovider`. For a small change, run relevant existing tests first, then required broader checks.
- Rendering integration tests need a working backend/display. Report genuine rendering failures separately; do not discard failed logs or call an unrun suite passed.
- At the reviewed cleanup snapshot, supplied logs report 654 full-suite and 441 affected tests passing. Supplied two-before/one-after CPU captures are identical for all five methods with `PYTHONHASHSEED=0`. These are snapshot evidence, not a permanent guarantee for later changes.
- Before/after refactors should compare logged values and scientific state, not only file existence. Exclude only documented volatile timing/source-identity fields. Pre-existing pickle ordering can affect raw replay-index checksums across processes; preserve content checks and document any fixed hash seed used.

## Documentation and review

Read the existing documents relevant to the task. They are tracked in Git:

```text
docs/
  AGENTS.md                                    this guide
  implement/                                   design, implementation and launch records
    DM_CONTROL_TASK_COMPATIBILITY.md           verified reward-label task groups
    LAPLACE_ENSEMBLE_DESIGN.md                 Laplace-sampled ensemble design
    LAPLACE_PRECISION_AUDIT.md                 what LCG's historical precision computes
    PLAN2EXPLORE_DESIGN.md                     Plan2Explore adaptation design
    LCG_PREDICTOR_DESIGN.md                    predictor-based LCG design, equations and checkpoint schema
    REWARD_SCALING.md                          LCG policy-reward scaling modes
    REWARD_FREE_EXPERIMENT_NOTES.md            as-built step notes and evidence
    REWARD_FREE_EXPERIMENT_PROGRESS.md         to-do list and status
    REWARD_FREE_EXPERIMENT_LAUNCH_CHECKLIST.md production launch checklist
  analysis/
    reward_free_experiment_analysis.md         checks for the pilot and later results
  changes/                                     review packages (gitignored)
```

Update existing files rather than adding parallel trackers.

Review packages should contain the requested complete current source/config/scripts/tests, a diff against the stated starting commit, exact commands/exit codes, evidence and SHA-256 manifest. Exclude credentials, caches, large weights and replay unless specifically requested. Codex performs independent review; do not describe an implementation as approved before that review.

When this guide conflicts with code or a newer user decision, identify the conflict and correct the relevant documentation within scope. Do not launch additional experiments merely to resolve a stale comment.
