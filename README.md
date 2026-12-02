# Replay Ratio Scaling with Resets (SR-SAC) + Adaptive Reset
Student Name：Guangyu Zhou

Paper: D'Oro et al., Sample-Efficient Reinforcement Learning by Breaking the Replay Ratio Barrier, ICLR 2023.

This code does two things:

1. **Reproduces the main idea of the paper.** It trains SAC with and without resets
   (SR-SAC) at replay ratios 1, 4 and 16, and checks that resets help more as the
   replay ratio grows.
2. **Tests my extension.** It measures the share of dormant neurons in the critic
   (Sokar et al., 2023) and uses it to decide when to reset (adaptive reset),
   instead of resetting every K updates.

## Files

- `speed_test.py`: SAC agent, replay buffer, DMC wrapper, dormant-neuron calculation, and a quick runtime check.
- `train.py`: Trains a single run (`--mode none | fixed | adaptive`).
- `run_main.sh`: Runs SAC and fixed-interval SR-SAC across tasks, replay ratios (1, 4, 16), and seeds.
- `run_adaptive.sh`: Runs adaptive-reset experiments across tasks, replay ratios, and seeds.
- `plot.py`: Generates plots and prints summary metrics from saved CSV logs.
- `results/`: Saved experiment logs (`config.json`, `eval.csv`, `dormant.csv`, `resets.csv`).

## Setup

Tested on macOS (Apple Silicon) with Python 3.11 on CPU (Python 3.13 can cause `dm_control` dependency issues).

```bash
conda create -n rl-final python=3.11 -y
conda activate rl-final
pip install -r requirements.txt
```

## Quick test (about 1 minute)

```bash
python speed_test.py --steps 5000 --rr 1
```

This trains SAC for 5,000 steps on `hopper-stand`, prints the dormant share,
and estimates how long the full experiment will take on your machine.

## Train one run

```bash
# SAC
python train.py --task walker-run --rr 16 --mode none

# SR-SAC: reset every K = 200,000 updates
python train.py --task walker-run --rr 16 --mode fixed --reset_every 200000

# Adaptive reset: reset when the dormant share of the critic is above 0.09
python train.py --task walker-run --rr 16 --mode adaptive --threshold 0.09
```

Main options:

| Option | Default | Meaning |
|---|---|---|
| `--task` | `hopper-stand` | DMC task, `domain-task` (e.g. `walker-run`) |
| `--steps` | 100000 | Environment steps |
| `--rr` | 1 | Replay ratio (updates per environment step) |
| `--mode` | `none` | `none`, `fixed` or `adaptive` |
| `--reset_every` | 200000 | K for `fixed` mode, in updates |
| `--threshold` | none | Dormant share that triggers a reset in `adaptive` mode |
| `--min_gap` | 50000 | `adaptive`: at least this many updates between resets |
| `--seed` | 0 | Random seed |

Each run saves its outputs to `results/<task>_<mode>_rr<RR>_s<seed>/` (`config.json`, `eval.csv`, `dormant.csv`, and `resets.csv`).

## Reproduce all experiments

Each script runs 3 jobs at the same time. Keep the computer plugged in and awake.

```bash
caffeinate -i bash run_main.sh hopper-stand   # about 7 hours on a MacBook
caffeinate -i bash run_main.sh walker-run     # about 7 hours
caffeinate -i bash run_adaptive.sh            # about 7 hours
```

## Make the figures

```bash
python plot.py --task hopper-stand
python plot.py --task walker-run
```
Outputs are saved to `plots/` (`rr_<task>.png`, `curves_<task>.png`, `dormant_<task>.png`). Final return is the mean of the last 3 evaluations (`80k`, `90k`, `100k` steps), with standard error reported across `3` seeds.



## Main Differences from the Paper

- **Scope & budget**: 2 DMC tasks (`hopper-stand`, `walker-run`) vs. 15 tasks; `100k` steps vs. `500k`; replay ratios `1, 4, 16` vs. up to `128`; `3` seeds vs. `5`.
- **Reset & stack**: Fixed reset every `200k` updates vs. `2.56M` in the paper; implemented in PyTorch vs. JAX.



