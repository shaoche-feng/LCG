#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root.
#  ex: GPU=1 SEED=0 DOMAIN=walker TASK=walk LABEL=gaussian-h10-ema bash scripts/run_100k.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# -------------------------------------------------------------------
# Editable launch settings
# -------------------------------------------------------------------
SEED="${SEED:?Set SEED, e.g. 0 or 1}"

GPU="${GPU:?Set GPU, e.g. 0 or 1}"
PYTHON="${PYTHON:-python}"

# One W&B project shared by controllers and seeds; runs are named <LABEL>-<domain>-<task>-s<SEED>.
WANDB_PROJECT="${WANDB_PROJECT:-diamond-dmc-100k}"

LABEL="${LABEL:?Set LABEL, e.g. gaussian-h10-ema}" # output label of the controller configuration

OUTPUT_ROOT="$REPO_ROOT/outputs/$LABEL"
LOG_ROOT="$REPO_ROOT/logs/$LABEL"

# Controller and protocol overrides (docs/CONTROLLER.md). Change only the intended settings
# between runs. The reward model's seq_length is pinned because it is otherwise derived from
# the horizon.
CONTROLLER_OVERRIDES=(
    agent=pmpo_beta
    agent.actor_critic.prior_refresh_interval=500
    agent.actor_critic.entropy_coef=0.01
    agent.actor_critic.actor_distribution=tanh_gaussian
    agent.actor_critic.slow_critic_coef=1.0
    agent.actor_critic.slow_critic_rate=0.02
    world_model_env.horizon=10
    rew_end_model.training.seq_length=19
)
PROTOCOL_OVERRIDES=(
    env=dm_control
    training.compile_wm=false
    collection.train.steps_per_epoch=500
    collection.train.num_steps_total=100000
    rew_end_model.training.batch_size=8
    intrinsic_reward.enabled=false
    +pmpo_diagnostic=bounded_full_loop
    pmpo_diagnostic.max_epochs=260
)

# Computation and EGL rendering on the selected physical GPU.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPU"
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID="$GPU"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# One dm_control domain and task per launch. Only Walker Walk has been run with this
# controller; other tasks are untested.
DOMAIN="${DOMAIN:?Set DOMAIN, e.g. walker}"
TASK="${TASK:?Set TASK, e.g. walk}"

RUN_DIR="$OUTPUT_ROOT/${DOMAIN}-${TASK}/seed_$SEED"
LOG_NAME="${DOMAIN}-${TASK}-s${SEED}"

# -------------------------------------------------------------------
# Preflight: refuse an existing training output before starting work.
# Resume an interrupted run separately with scripts/resume.sh.
# -------------------------------------------------------------------
if [[ -e "$RUN_DIR" ]]; then
    printf 'Output already exists: %s\n' "$RUN_DIR" >&2
    printf 'Use scripts/resume.sh for an interrupted run.\n' >&2
    exit 1
fi

mkdir -p "$LOG_ROOT"

# Unique directory for this invocation's terminal logs.
ATTEMPT_DIR="$(mktemp -d \
    "$LOG_ROOT/$(date +%Y%m%d-%H%M%S)-${LOG_NAME}-XXXXXX")"

# Launcher logs: every message and the training output, stdout and stderr kept apart (both still
# on the terminal).
LAUNCH_LOG="$ATTEMPT_DIR/launcher.stdout.log"
ERROR_LOG="$ATTEMPT_DIR/launcher.stderr.log"

exec > >(tee -a "$LAUNCH_LOG") \
     2> >(tee -a "$ERROR_LOG" >&2)

printf '%s | %s %s | GPU %s | seed %s | git %s\n' \
    "$LABEL" "$DOMAIN" "$TASK" "$GPU" "$SEED" "$(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo '-dirty')"
printf 'Output: %s\nTerminal logs: %s\n' "$RUN_DIR" "$ATTEMPT_DIR"

# -------------------------------------------------------------------
# Training
# -------------------------------------------------------------------
"$PYTHON" -u src/main.py \
    "${CONTROLLER_OVERRIDES[@]}" \
    "${PROTOCOL_OVERRIDES[@]}" \
    "env.train.domain_name=$DOMAIN" \
    "env.train.task_name=$TASK" \
    "common.seed=$SEED" \
    "common.devices=$GPU" \
    wandb.mode=online \
    "wandb.project=$WANDB_PROJECT" \
    "wandb.group=$LABEL" \
    "wandb.name=${LABEL}-${LOG_NAME}" \
    "hydra.run.dir=$RUN_DIR"

printf '\n%s %s %s seed %s completed.\n' "$LABEL" "$DOMAIN" "$TASK" "$SEED"
printf 'Terminal logs: %s\n' "$ATTEMPT_DIR"
