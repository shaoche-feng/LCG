#!/usr/bin/env bash
# Matched-start intrinsic-reward following test: one job at a time on GPU $GPU.
# usage: GPU=1 bash queue.sh <cem repo> <rf repo> <python> <method>...
C=$1; RF=$2; PY=$3; shift 3
cd $C
R=analysis/results/intrinsic_following
mkdir -p $R/logs
for m in "$@"; do for d in walker hopper; do for s in steps_005500 steps_050000 steps_095000; do
  M=$RF/outputs/exploration_analysis/$m/$d/seed_0/milestones/$s
  O=$R/$m/$d/$s; L=$R/logs/$m-$d-$s.log
  [ -e $O/summary.json ] && { echo "$m $d $s already done"; continue; }
  if [ ! -f $M/manifest.json ]; then echo "$m $d $s MISSING $M"; continue; fi
  echo "$m $d $s start $(date +%T)"
  CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
    nice -n 10 $PY analysis/scripts/cem_planner/cem_intrinsic_following.py --rf-src $RF/src --method $m \
    --milestone $M --out $O --seeds 1001 1002 1003 1004 --decisions 50 \
    --horizon 15 --candidates 32 --iters 2 --elites 8 > $L 2>&1
  echo "$m $d $s exit $? $(date +%T)"
done; done; done
echo ALL_DONE
