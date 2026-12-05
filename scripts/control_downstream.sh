#!/usr/bin/env bash
set -euo pipefail

# Downstream controller tuning: adapt one method's milestone (default: 100k) with a controller configuration
# from config/control_tuning/<TUNING>.yaml. Same structure as pilot_downstream.sh. Run inside tmux.
#
#   GPU=0 LABEL=plan2explore RUN_GROUPS=hopper TASKS=stand TUNING=hopper/hopper_r500_e0p05 bash scripts/control_downstream.sh
#   GPU=1 LABEL=laplace-ensemble RUN_GROUPS=walker TASKS=walk TUNING=walker/walker_r100_e0p01 bash scripts/control_downstream.sh
#
# LABEL       method whose exploration run is adapted (outputs/<LABEL>/<group>/seed_<EXPLORATION_SEED>), e.g.
#             uniform | plan2explore | full-ensemble | laplace-ensemble | lcg | lcg-data-scaled | lcg-predictor |
#             lcg-predictor-div5000
# TUNING      a file in config/control_tuning/ without .yaml, by its path there: <folder>/<name> (configurations are
#             grouped in folders by domain, e.g. hopper/hopper_r500_e0p05; earlier ones under archive/); passed
#             as +control_tuning=<TUNING>, so each run's saved config.yaml records its settings. Outputs, logs and
#             W&B names use <name> alone (file names are unique across the folders).
# RUN_GROUPS  comma-separated task groups (below), e.g. hopper or hopper,acrobot (required)
# TASKS       optional comma-separated task filter within those groups (default: every task of the group)
# MILESTONE_STEPS  the milestone(s) to adapt, by collected steps (default 100000; e.g. "50000,100000")
# Seeds default to 0; override with EXPLORATION_SEED and ADAPTATION_SEED.
# A configuration that sets actor_critic.training.actor_init (written with the Plan2Explore run's path) starts the
# task policy from the adapted method's OWN exploration actor: outputs/<LABEL>/<group>/seed_<EXPLORATION_SEED>/
# checkpoints/state.pt (the trainer refuses another run's actor). For LABEL=plan2explore this is the written path.
#
# Outputs: a tuning run folder per method, configuration and group, never the original run folder:
#   outputs/tuning/<LABEL>/<name>/control_tuning.yaml             copy of the configuration (must stay the same)
#   outputs/tuning/<LABEL>/<name>/<group>/seed_<N>/
#       config   -> outputs/<LABEL>/<group>/seed_<N>/config        (symlink: the run's exploration identity)
#       dataset  -> outputs/<LABEL>/<group>/seed_<N>/dataset       (symlink: the replay the milestones refer to)
#       milestones/steps_<S>/                                      (hard links of the selected milestones' files)
#       downstream/steps_<S>/<task>/seed_<M>/                      (the adaptation outputs)
# The milestones are hard-linked, not symlinked: downstream_main.py resolves milestone paths, and the trainer writes
# next to the (resolved) milestone, so a symlinked milestone would put the outputs into the original run. A
# milestone reaches its replay by the relative path ../../dataset/train, through the dataset symlink. Each
# configuration has its own folder, so different configurations can run in parallel (e.g. one per GPU).

# Run from the repository root.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# -------------------------------------------------------------------
# Editable launch settings
# -------------------------------------------------------------------
EXPLORATION_SEED="${EXPLORATION_SEED:-0}"
ADAPTATION_SEED="${ADAPTATION_SEED:-0}"

GPU="${GPU:?Set GPU, e.g. 0 or 1}"
PYTHON="${PYTHON:-python}"

LABEL="${LABEL:?Set LABEL, e.g. plan2explore}"   # output label of the method (data/milestone.py OUTPUT_LABELS)
TUNING="${TUNING:?Set TUNING to a file in config/control_tuning (<folder>/<name>, without .yaml)}"
TUNING_NAME="${TUNING##*/}"  # the file name: outputs, logs and W&B names
RUN_GROUPS="${RUN_GROUPS:?Set RUN_GROUPS, e.g. hopper}"
TASKS="${TASKS:-}"
MILESTONE_STEPS="${MILESTONE_STEPS:-100000}"

# One W&B project per task group and task for the tuning runs, shared by methods, configurations and seeds:
# <TUNING_PROJECT_PREFIX>-<group>-<task>. Runs are grouped by task (<domain>-<task>, e.g. walker-stand) and named
# <method>-<cell>[-es<N>][-ds<M>] (seeds only when not 0), e.g. lcgp-div5000-r500_e0p05: METHOD_SHORT abbreviates the
# label, the cell is the configuration name without its group prefix (walker_r500_e0p05 -> r500_e0p05; other names,
# e.g. archive/ ones, stay whole). scripts/wandb_controller_grid.py uses the same short method names.
TUNING_PROJECT_PREFIX="${TUNING_PROJECT_PREFIX:-control-tuning}"
method_short() {  # method_short <label>: the short method name used in W&B run names
    case "$1" in
        plan2explore) printf p2e ;;
        lcg-predictor-div5000) printf lcgp-div5000 ;;
        laplace-ensemble) printf laplace ;;
        full-ensemble) printf ensemble ;;
        lcg-data-scaled-div1000) printf lcgds-div1000 ;;
        *) printf '%s' "$1" ;;
    esac
}
METHOD_SHORT="$(method_short "$LABEL")"

# Actor x world-model swap (optional): ACTOR_LABEL names another method whose exploration actor starts the task policy
# on LABEL's milestone; ACTOR_INIT is its checkpoint (default outputs/<ACTOR_LABEL>/<group>/seed_<EXPLORATION_SEED>/
# checkpoints/state.pt). The run sets actor_critic.training.actor_init_other_run=true, gets its own output folder
# outputs/tuning/<LABEL>/<name>-actor-<ACTOR_LABEL>/ and the W&B name suffix -actor_<short name>. Needs a configuration
# with actor_init. Default: LABEL's own actor.
ACTOR_LABEL="${ACTOR_LABEL:-$LABEL}"
ACTOR_INIT="${ACTOR_INIT:-}"
SWAP=0
[[ "$ACTOR_LABEL" != "$LABEL" ]] && SWAP=1

TUNING_FILE="$REPO_ROOT/config/control_tuning/$TUNING.yaml"
USES_ACTOR_INIT=0  # the configuration starts the task policy from an exploration actor (see above)
grep -Eq '^[[:space:]]+actor_init:' "$TUNING_FILE" 2>/dev/null && USES_ACTOR_INIT=1
if (( SWAP && ! USES_ACTOR_INIT )); then
    printf 'ACTOR_LABEL=%s needs a configuration with actor_critic.training.actor_init (%s has none)\n' \
        "$ACTOR_LABEL" "$TUNING" >&2
    exit 1
fi
SOURCE_ROOT="$REPO_ROOT/outputs/$LABEL"                 # the exploration runs (read only)
OUTPUT_ROOT="$REPO_ROOT/outputs/tuning/$LABEL/$TUNING_NAME"  # this configuration's tuning run folders
(( SWAP )) && OUTPUT_ROOT+="-actor-$ACTOR_LABEL"
LOG_ROOT="$REPO_ROOT/logs/control_tuning/$LABEL"

# Computation on the selected GPU; EGL rendering on the same GPU, chosen by UUID before the first task (below).
export CUDA_VISIBLE_DEVICES="$GPU"
export MUJOCO_GL=egl
unset MUJOCO_EGL_DEVICE_ID
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# Group label | actual dm_control domain | adapted tasks
TASK_GROUPS=(
    'walker|walker|stand,walk,run'
    'cartpole-balance|cartpole|balance,balance_sparse'
    'cartpole-swingup|cartpole|swingup,swingup_sparse'
    'hopper|hopper|stand,hop'
    'acrobot|acrobot|swingup,swingup_sparse'
)

contains() {  # contains <comma-separated list> <item>
    [[ ",$1," == *",$2,"* ]]
}

group_domain() {  # group_domain <task group>: its dm_control domain (TASK_GROUPS)
    local entry group domain tasks
    for entry in "${TASK_GROUPS[@]}"; do
        IFS='|' read -r group domain tasks <<< "$entry"
        if [[ "$group" == "$1" ]]; then printf '%s' "$domain"; return; fi
    done
}

milestone_name() {  # milestone_name <collected steps>  (data/milestone.py milestone_name)
    printf 'steps_%06d' "$1"
}

# -------------------------------------------------------------------
# Selection: the chosen groups and their (filtered) tasks
# -------------------------------------------------------------------
if [[ ! -f "$TUNING_FILE" ]]; then
    printf 'No tuning configuration %s; available:\n' "$TUNING_FILE" >&2
    (cd "$REPO_ROOT/config/control_tuning" && find . -name '*.yaml' | sed 's|^[.]/||; s|[.]yaml$||' | sort) >&2
    exit 1
fi

SELECTED=()      # "group|tasks" entries
KNOWN_GROUPS=""
for entry in "${TASK_GROUPS[@]}"; do
    IFS='|' read -r group domain tasks <<< "$entry"
    KNOWN_GROUPS="$KNOWN_GROUPS,$group"
    contains "$RUN_GROUPS" "$group" || continue
    IFS=',' read -r -a task_list <<< "$tasks"
    chosen=()
    for task in "${task_list[@]}"; do
        if [[ -z "$TASKS" ]] || contains "$TASKS" "$task"; then
            chosen+=("$task")
        fi
    done
    if (( ${#chosen[@]} == 0 )); then
        printf 'Group %s has none of the tasks %s (its tasks: %s)\n' "$group" "$TASKS" "$tasks" >&2
        exit 1
    fi
    SELECTED+=("$group|$(IFS=','; echo "${chosen[*]}")")
    if [[ -z "${CHECK_DOMAIN:-}" ]]; then  # the EGL render check renders the first selected task's domain
        CHECK_DOMAIN="$domain"
        CHECK_TASK="${chosen[0]}"
    fi
done
IFS=',' read -r -a requested <<< "$RUN_GROUPS"
for group in "${requested[@]}"; do
    if ! contains "$KNOWN_GROUPS" "$group"; then
        printf 'Unknown task group %s (known: %s)\n' "$group" "${KNOWN_GROUPS#,}" >&2
        exit 1
    fi
done
IFS=',' read -r -a step_list <<< "$MILESTONE_STEPS"

# -------------------------------------------------------------------
# Downstream: one tuning run folder and one task
# The Python launcher adapts the selected milestone(s) with the tuning configuration.
# -------------------------------------------------------------------
run_downstream() {
    local group="$1"
    local task="$2"

    local run_dir="$OUTPUT_ROOT/$group/seed_$EXPLORATION_SEED"
    local milestones_dir="$run_dir/milestones"
    local log_name="${group}-${task}-es${EXPLORATION_SEED}-ds${ADAPTATION_SEED}"
    local log_file="$ATTEMPT_DIR/${log_name}.log"

    printf '\n=== Downstream (%s): %s / %s ===\n' "$TUNING" "$group" "$task"
    printf 'Milestones: %s (steps %s)\nLog: %s\n' "$milestones_dir" "$MILESTONE_STEPS" "$log_file"
    local init=()
    if (( USES_ACTOR_INIT )); then  # this method's own exploration actor, or ACTOR_LABEL's (the swap)
        local actor="${ACTOR_INIT:-outputs/$ACTOR_LABEL/$group/seed_$EXPLORATION_SEED/checkpoints/state.pt}"
        init=("actor_critic.training.actor_init=$actor")
        (( SWAP )) && init+=("actor_critic.training.actor_init_other_run=true")
        printf 'Task policy starts from: %s%s\n' "$actor" "$( (( SWAP )) && printf ' (%s actor, swap)' "$ACTOR_LABEL")"
    fi

    # One W&B run, shared by the selected milestones: group <domain>-<task>, name <method>-<cell>[-actor_<m>][-es<N>]
    # [-ds<M>].
    local cell="${TUNING_NAME#"${group//-/_}_"}"
    local wandb_name="${METHOD_SHORT}-${cell}"
    if (( SWAP )); then wandb_name+="-actor_$(method_short "$ACTOR_LABEL")"; fi
    if (( EXPLORATION_SEED != 0 )); then wandb_name+="-es${EXPLORATION_SEED}"; fi
    if (( ADAPTATION_SEED != 0 )); then wandb_name+="-ds${ADAPTATION_SEED}"; fi
    "$PYTHON" -u src/downstream_main.py \
        "+control_tuning=$TUNING" \
        "initialization.milestones_dir=$milestones_dir" \
        "initialization.milestone_steps=[$MILESTONE_STEPS]" \
        "downstream.task_name=$task" \
        "downstream.seed=$ADAPTATION_SEED" \
        "${init[@]}" \
        downstream.mode=train \
        "common.devices=$GPU" \
        wandb.mode=online \
        "wandb.project=${TUNING_PROJECT_PREFIX}-${group}-${task}" \
        "wandb.group=$(group_domain "$group")-${task}" \
        "wandb.name=${wandb_name}" \
        > >(tee "$log_file") \
        2> >(tee "${log_file%.log}.stderr.log" >&2)
}

# -------------------------------------------------------------------
# Preflight, before anything is created: the source runs and milestones exist; the configuration matches the copy
# recorded by an earlier invocation; an existing tuning run folder links to the same source run; no output of the
# selected tasks exists yet (as pilot_downstream.sh).
# -------------------------------------------------------------------
if [[ -e "$OUTPUT_ROOT/control_tuning.yaml" ]] && ! cmp -s "$TUNING_FILE" "$OUTPUT_ROOT/control_tuning.yaml"; then
    printf '%s differs from the configuration recorded for this folder (%s).\n' "$TUNING_FILE" \
        "$OUTPUT_ROOT/control_tuning.yaml" >&2
    printf 'A changed configuration needs a new name (a new file in config/control_tuning).\n' >&2
    exit 1
fi
for entry in "${SELECTED[@]}"; do
    IFS='|' read -r group tasks <<< "$entry"
    IFS=',' read -r -a task_list <<< "$tasks"
    source_dir="$SOURCE_ROOT/$group/seed_$EXPLORATION_SEED"
    run_dir="$OUTPUT_ROOT/$group/seed_$EXPLORATION_SEED"

    items=(milestones config/exploration.yaml dataset)
    (( USES_ACTOR_INIT )) && items+=(checkpoints/state.pt)  # the task policy's starting actor
    for item in "${items[@]}"; do
        if [[ ! -e "$source_dir/$item" ]]; then
            printf 'Missing in the exploration run: %s/%s\n' "$source_dir" "$item" >&2
            exit 1
        fi
    done
    swap_actor="${ACTOR_INIT:-outputs/$ACTOR_LABEL/$group/seed_$EXPLORATION_SEED/checkpoints/state.pt}"
    if (( SWAP )) && [[ ! -f "$swap_actor" ]]; then
        printf 'Missing swap actor (ACTOR_LABEL=%s): %s\n' "$ACTOR_LABEL" "$swap_actor" >&2
        exit 1
    fi
    for steps in "${step_list[@]}"; do
        if [[ ! -f "$source_dir/milestones/$(milestone_name "$steps")/manifest.json" ]]; then
            printf 'Missing milestone: %s/milestones/%s\n' "$source_dir" "$(milestone_name "$steps")" >&2
            exit 1
        fi
    done
    for link in config dataset; do
        if [[ -e "$run_dir/$link" || -L "$run_dir/$link" ]] && \
                [[ "$(readlink -f "$run_dir/$link")" != "$(readlink -f "$source_dir/$link")" ]]; then
            printf '%s/%s does not link to %s/%s\n' "$run_dir" "$link" "$source_dir" "$link" >&2
            exit 1
        fi
    done
    for steps in "${step_list[@]}"; do
        name="$(milestone_name "$steps")"
        if [[ -e "$run_dir/milestones/$name" ]] && \
                ! cmp -s "$run_dir/milestones/$name/manifest.json" "$source_dir/milestones/$name/manifest.json"; then
            printf '%s/milestones/%s is not the exploration run'"'"'s milestone\n' "$run_dir" "$name" >&2
            exit 1
        fi
        for task in "${task_list[@]}"; do
            for existing in "$run_dir/downstream/$name/$task/seed_$ADAPTATION_SEED" \
                            "$run_dir/downstream/$name/$task/.seed_$ADAPTATION_SEED.tmp"; do
                if [[ -e "$existing" ]]; then
                    printf 'Output already exists: %s\n' "$existing" >&2
                    exit 1
                fi
            done
        done
    done
    for task in "${task_list[@]}"; do
        if [[ -e "$run_dir/downstream/wandb_${task}_seed_${ADAPTATION_SEED}.json" ]]; then
            printf 'Output already exists: %s\n' "$run_dir/downstream/wandb_${task}_seed_${ADAPTATION_SEED}.json" >&2
            exit 1
        fi
    done
done

# -------------------------------------------------------------------
# Tuning run folders: links to the exploration run, hard-linked milestones (no copies of the data).
# -------------------------------------------------------------------
mkdir -p "$OUTPUT_ROOT"
[[ -e "$OUTPUT_ROOT/control_tuning.yaml" ]] || cp -- "$TUNING_FILE" "$OUTPUT_ROOT/control_tuning.yaml"
for entry in "${SELECTED[@]}"; do
    IFS='|' read -r group tasks <<< "$entry"
    source_dir="$SOURCE_ROOT/$group/seed_$EXPLORATION_SEED"
    run_dir="$OUTPUT_ROOT/$group/seed_$EXPLORATION_SEED"
    mkdir -p "$run_dir/milestones"
    for link in config dataset; do
        [[ -L "$run_dir/$link" ]] || ln -s -- "$(readlink -f "$source_dir/$link")" "$run_dir/$link"
    done
    for steps in "${step_list[@]}"; do
        name="$(milestone_name "$steps")"
        [[ -e "$run_dir/milestones/$name" ]] || cp -al -- "$source_dir/milestones/$name" "$run_dir/milestones/$name"
    done
done

mkdir -p "$LOG_ROOT"

# Unique directory for this invocation's terminal logs.
ATTEMPT_DIR="$(mktemp -d \
    "$LOG_ROOT/$(date +%Y%m%d-%H%M%S)-${TUNING_NAME}-XXXXXX")"
cp -- "$TUNING_FILE" "$ATTEMPT_DIR/control_tuning.yaml"

# Combined launcher logs: every message and every phase's output, stdout and stderr kept apart (both
# still on the terminal); the per-phase logs below are kept as well.
LAUNCH_LOG="$ATTEMPT_DIR/launcher.stdout.log"
ERROR_LOG="$ATTEMPT_DIR/launcher.stderr.log"

exec > >(tee -a "$LAUNCH_LOG") \
     2> >(tee -a "$ERROR_LOG" >&2)

printf '%s control tuning %s | GPU %s | exploration seed %s | adaptation seed %s | milestone steps %s\n' \
    "$LABEL" "$TUNING" "$GPU" "$EXPLORATION_SEED" "$ADAPTATION_SEED" "$MILESTONE_STEPS"
printf 'Groups and tasks: %s\n' "${SELECTED[*]}"
printf 'Tuning configuration (%s):\n' "$TUNING_FILE"
grep -v '^\s*#' "$TUNING_FILE" | sed '/^\s*$/d; s/^/  /'
printf 'Exploration runs: %s\nOutputs: %s\nTerminal logs: %s\n' "$SOURCE_ROOT" "$OUTPUT_ROOT" "$ATTEMPT_DIR"

# -------------------------------------------------------------------
# EGL device: the one whose GPU is $GPU (by UUID), checked by rendering $CHECK_DOMAIN before anything is trained.
# EGL numbers every GPU of the machine in its own order; under Slurm a job sees the node's GPUs while owning one, so
# EGL device <GPU> and "the first usable EGL device" both left the first evaluation hanging on some nano5 nodes.
# -------------------------------------------------------------------
if ! EGL_DEVICE="$("$PYTHON" scripts/select_egl_device.py --gpu "$GPU" --domain "$CHECK_DOMAIN" --task "$CHECK_TASK" \
        | tail -n 1)" || [[ ! "$EGL_DEVICE" =~ ^[0-9]+$ ]]; then
    printf 'No working EGL device for GPU %s on %s (see the messages above); nothing was trained.\n' \
        "$GPU" "$(hostname)" >&2
    exit 1
fi
export MUJOCO_EGL_DEVICE_ID="$EGL_DEVICE"
printf 'EGL device %s renders on GPU %s (%s)\n' "$EGL_DEVICE" "$GPU" "$(hostname)"

# -------------------------------------------------------------------
# Adapt every selected task, one task at a time.
# -------------------------------------------------------------------
for entry in "${SELECTED[@]}"; do
    IFS='|' read -r group tasks <<< "$entry"
    IFS=',' read -r -a task_list <<< "$tasks"

    for task in "${task_list[@]}"; do
        run_downstream "$group" "$task"
    done
done

printf '\nAll %s control-tuning (%s) adaptations completed.\n' "$LABEL" "$TUNING"
printf 'Outputs: %s\nTerminal logs: %s\n' "$OUTPUT_ROOT" "$ATTEMPT_DIR"
