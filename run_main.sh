#!/bin/bash
# Run the main experiment: SAC (none) and SR-SAC (fixed)
# on each task x RR 1/4/16 x 3 seeds.
# Runs MAX_JOBS jobs at the same time.
#
# Usage:
#   bash run_main.sh                 # both tasks
#   bash run_main.sh hopper-stand    # one task only

STEPS=100000
K=200000
MAX_JOBS=3
TASKS=${@:-"hopper-stand walker-run"}

mkdir -p logs
for task in $TASKS; do
  for rr in 16 4 1; do
    for seed in 0 1 2; do
      for mode in none fixed; do
        # Wait until fewer than MAX_JOBS runs are going.
        while [ "$(jobs -r | wc -l)" -ge "$MAX_JOBS" ]; do
          sleep 10
        done
        name="${task}_${mode}_rr${rr}_s${seed}"
        echo "Start: $name"
        OMP_NUM_THREADS=2 python train.py --task "$task" --rr "$rr" --seed "$seed" \
          --mode "$mode" --steps "$STEPS" --reset_every "$K" > "logs/${name}.log" 2>&1 &
      done
    done
  done
done

wait
echo "All runs finished."
