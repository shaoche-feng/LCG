#!/usr/bin/env bash
# Whole-episode videos: frozen world models driven by TD-MPC2 actions, one job at a time on GPU $GPU.
# usage: H=<scfeng dir> PY=<python> GPU=1 bash run_models.sh <run domain> <method>...
#   run domain: cartpole-balance | cartpole-swingup | walker | hopper (references: every task of that run)
C=$H/LCG-cem-planner; RF=$H/LCG-reward-free-experiment; R=$C/analysis/results/tdmpc2_reference_rollout_fidelity
d=$1; shift
case $d in cartpole-balance) refs="cartpole-balance cartpole-balance-sparse";; cartpole-swingup) refs="cartpole-swingup cartpole-swingup-sparse";;
  walker) refs="walker-stand walker-walk walker-run";; hopper) refs="hopper-stand hopper-hop";; esac
mkdir -p $R/logs
for m in "$@"; do
  O=$R/episodes/$m/$d
  [ -e $O/settings.json ] && { echo "$m $d done, skip"; continue; }
  echo "$m $d start $(date +%T)"
  (cd $C && CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 $PY analysis/scripts/tdmpc2_reference/wm_episode.py \
    --rf-src $RF/src --method $m --run $RF/outputs/$m/$d/seed_0 --refs $(for t in $refs; do echo $R/reference/$t; done) \
    --out $O > $R/logs/episodes-$m-$d.log 2>&1)
  echo "$m $d exit $? $(date +%T)"
done
