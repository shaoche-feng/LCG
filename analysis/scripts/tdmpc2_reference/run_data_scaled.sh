#!/usr/bin/env bash
# lcg-data-scaled runs through wm_fidelity.py and wm_episode.py, one job at a time on GPU $GPU.
# usage: H=<scfeng dir> PY=<python> GPU=1 bash run_data_scaled.sh <run domain>:<run dir> ...
C=$H/LCG-cem-planner; RF=$H/LCG-reward-free-experiment; R=$C/analysis/results/tdmpc2_reference_rollout_fidelity
S=$C/analysis/scripts/tdmpc2_reference; m=lcg-data-scaled
mkdir -p $R/logs
for dr in "$@"; do
  d=${dr%%:*}; run=${dr#*:}
  case $d in cartpole-balance) refs="cartpole-balance cartpole-balance-sparse";; cartpole-swingup) refs="cartpole-swingup cartpole-swingup-sparse";;
    walker) refs="walker-stand walker-walk walker-run";; hopper) refs="hopper-stand hopper-hop";; esac
  R_ARGS=$(for t in $refs; do echo $R/reference/$t; done)
  for kind in models episodes; do
    O=$R/$kind/$m/$d
    [ -e $O/settings.json ] && { echo "$kind $d done, skip"; continue; }
    script=wm_fidelity.py; [ $kind = episodes ] && script=wm_episode.py
    echo "$kind $d start $(date +%T)"
    (cd $C && CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 nice -n 10 $PY $S/$script \
      --rf-src $RF/src --method $m --run $run --refs $R_ARGS --out $O > $R/logs/$kind-$m-$d.log 2>&1)
    echo "$kind $d exit $? $(date +%T)"
  done
done
echo ALL_DONE
