#!/bin/bash
# Run my method: adaptive reset (reset when the dormant share passes THRESHOLD)
# on each task x RR 1/4/16 x 3 seeds.
# Runs MAX_JOBS jobs at the same time.
#
# Usage:
#   bash run_adaptive.sh                 # both tasks
#   bash run_adaptive.sh hopper-stand    # one task only

STEPS=100000
THRESHOLD=0.09
MAX_JOBS=3
TASKS=${@:-"hopper-stand walker-run"}

mkdir -p logs
for task in $TASKS; do
  for rr in 16 4 1; do
    for seed in 0 1 2; do
      # Wait until fewer than MAX_JOBS runs are going.
      while [ "$(jobs -r | wc -l)" -ge "$MAX_JOBS" ]; do
        sleep 10
      done
      name="${task}_adaptive_rr${rr}_s${seed}"
      echo "Start: $name"
      OMP_NUM_THREADS=2 python train.py --task "$task" --rr "$rr" --seed "$seed" \
        --mode adaptive --threshold "$THRESHOLD" --steps "$STEPS" > "logs/${name}.log" 2>&1 &
    done
  done
done

wait
echo "All runs finished."
