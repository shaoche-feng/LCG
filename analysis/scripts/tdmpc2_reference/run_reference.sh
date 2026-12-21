#!/usr/bin/env bash
# Collect TD-MPC2 reference trajectories and select clips, one task at a time on GPU $GPU.
# usage: GPU=1 bash run_reference.sh <task>...   (task: TD-MPC2 name, e.g. cartpole-balance-sparse)
H=$HOME/scfeng; C=$H/LCG-cem-planner; RF=$H/LCG-reward-free-experiment; R=$C/analysis/results/tdmpc2_reference_rollout_fidelity
PY=/home/bigking/anaconda3/envs/lcg/bin/python
mkdir -p $R/logs $R/reference
for t in "$@"; do
  case $t in cartpole-balance*) run=cartpole-balance;; cartpole-swingup*) run=cartpole-swingup;; walker-*) run=walker;; hopper-*) run=hopper;; esac
  case $t in cartpole-balance) cs=3;; cartpole-swingup) cs=2;; cartpole-swingup-sparse) cs=3;; *) cs=1;; esac  # lowest training seed in the native layout
  O=$R/reference/$t
  [ -e $O/summary.json ] && { echo "$t done, skip"; continue; }
  echo "$t start $(date +%T)"
  (cd $C && CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU PYTHONPATH=$H/tdmpc2_deps PYTHONDONTWRITEBYTECODE=1 \
    $PY analysis/scripts/tdmpc2_reference/collect_reference.py --tdmpc2 $H/tdmpc2/tdmpc2 --rf-src $RF/src \
    --milestone $RF/outputs/uniform/$run/seed_0/milestones/steps_100000 --task $t \
    --checkpoint $H/tdmpc2_checkpoints/dmcontrol/$t-$cs.pt --out $O > $R/logs/reference-$t.log 2>&1 && \
   $PY analysis/scripts/tdmpc2_reference/select_clips.py $O >> $R/logs/reference-$t.log 2>&1)
  echo "$t exit $? $(date +%T)"
done
