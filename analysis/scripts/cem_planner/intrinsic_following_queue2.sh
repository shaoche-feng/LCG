#!/usr/bin/env bash
# Matched-start intrinsic-reward following test: one job at a time on GPU $GPU. Several queues may share the
# job list: a job is claimed by creating its output directory (mkdir is atomic); claimed jobs are skipped.
# usage: GPU=0 [WAIT_PID=pid] bash intrinsic_following_queue2.sh <cem repo> <rf repo> <python> <method>...
C=$1; RF=$2; PY=$3; shift 3
cd $C
R=analysis/results/intrinsic_following
mkdir -p $R/logs
if [ -n "$WAIT_PID" ]; then echo "waiting for pid $WAIT_PID"; while kill -0 $WAIT_PID 2>/dev/null; do sleep 20; done; fi
for m in "$@"; do for d in walker hopper; do for s in steps_005500 steps_050000 steps_095000; do
  M=$RF/outputs/exploration_analysis/$m/$d/seed_0/milestones/$s
  O=$R/$m/$d/$s; L=$R/logs/$m-$d-$s.log
  if [ ! -f $M/manifest.json ]; then echo "$m $d $s MISSING $M"; continue; fi
  mkdir -p $(dirname $O)
  mkdir $O 2>/dev/null || { echo "$m $d $s claimed or done, skip"; continue; }
  echo "$m $d $s start GPU$GPU $(date +%T)"
  CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
    nice -n 10 $PY analysis/scripts/cem_planner/cem_intrinsic_following.py --rf-src $RF/src --method $m \
    --milestone $M --out $O --seeds 1001 1002 1003 1004 --decisions 50 \
    --horizon 15 --candidates 32 --iters 2 --elites 8 > $L 2>&1
  echo "$m $d $s exit $? GPU$GPU $(date +%T)"
done; done; done
echo ALL_DONE
