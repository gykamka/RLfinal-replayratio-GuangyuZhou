"""
Plot results saved by train.py.

Usage:
  python plot.py                 # reads the "results" folder
  python plot.py --task hopper-stand

Makes three figures in the "plots" folder:
  curves_<task>.png   - eval return over env steps (mean over seeds, shaded = standard error)
  rr_<task>.png       - final return vs replay ratio, one line per mode
  dormant_<task>.png  - dormant share in the critic over env steps (mean over seeds)

"Final return" = average of the last LAST_N evaluations (80k, 90k, 100k steps by default),
so one unlucky evaluation right after a reset does not decide the result.
It also prints a table with the same numbers.
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAST_N = 3
COLORS = {"none": "tab:orange", "fixed": "tab:blue", "adaptive": "tab:green"}
STYLES = {1: ":", 4: "--", 16: "-"}


def load_runs(results_dir, task):
    runs = []
    for run_dir in sorted(glob.glob(os.path.join(results_dir, f"{task}_*"))):
        cfg_path = os.path.join(run_dir, "config.json")
        if not os.path.exists(cfg_path):
            continue
        with open(cfg_path) as f:
            cfg = json.load(f)
        ev = np.atleast_1d(np.genfromtxt(os.path.join(run_dir, "eval.csv"), delimiter=",", names=True))
        dm = np.atleast_1d(np.genfromtxt(os.path.join(run_dir, "dormant.csv"), delimiter=",", names=True))
        if ev.size == 0:
            continue
        runs.append({"cfg": cfg, "eval": ev, "dormant": dm})
    return runs


def stderr(x):
    x = np.asarray(x, dtype=float)
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--task", default="hopper-stand")
    args = p.parse_args()
    os.makedirs("plots", exist_ok=True)

    runs = load_runs(args.results, args.task)
    if not runs:
        raise SystemExit("No runs found.")

    # Group runs with the same mode and RR (different seeds).
    groups = defaultdict(list)
    for r in runs:
        groups[(r["cfg"]["mode"], r["cfg"]["rr"])].append(r)

    # 1) Learning curves: mean over seeds, shaded = standard error.
    plt.figure(figsize=(8, 5))
    for (mode, rr), rs in sorted(groups.items()):
        if mode == "fixed" and rr == 1:
            continue  # no reset happens at RR=1, so this is the same as "none RR=1"
        n = min(len(r["eval"]) for r in rs)
        steps = rs[0]["eval"]["step"][:n]
        scores = np.array([r["eval"]["score"][:n] for r in rs])
        mean = scores.mean(0)
        se = scores.std(0, ddof=1) / np.sqrt(len(rs)) if len(rs) > 1 else np.zeros_like(mean)
        c, ls = COLORS.get(mode, "gray"), STYLES.get(rr, "-")
        plt.plot(steps, mean, color=c, linestyle=ls, label=f"{mode} RR={rr} ({len(rs)} seeds)")
        plt.fill_between(steps, mean - se, mean + se, color=c, alpha=0.12)
    plt.xlabel("Environment steps")
    plt.ylabel("Eval return")
    plt.title(f"Learning curves: {args.task}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"plots/curves_{args.task}.png", dpi=150, bbox_inches="tight")

    # 2) Final return vs replay ratio (like Figure 1(a) in the paper).
    plt.figure(figsize=(6, 5))
    by_mode = defaultdict(list)
    table = []
    for (mode, rr), rs in sorted(groups.items()):
        finals = [r["eval"]["score"][-LAST_N:].mean() for r in rs]
        by_mode[mode].append((rr, np.mean(finals), stderr(finals)))
        table.append((mode, rr, len(rs), np.mean(finals), stderr(finals), finals))
    for mode, pts in sorted(by_mode.items()):
        pts.sort()
        rrs, means, ses = zip(*pts)
        plt.errorbar(rrs, means, yerr=ses, marker="o", capsize=4,
                     color=COLORS.get(mode, "gray"), label=mode)
    plt.xscale("log", base=2)
    plt.xticks([1, 4, 16], ["1", "4", "16"])
    plt.xlabel("Replay ratio")
    plt.ylabel(f"Final eval return (mean of last {LAST_N} evals)")
    plt.title(f"Replay ratio scaling: {args.task}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"plots/rr_{args.task}.png", dpi=150, bbox_inches="tight")

    # 3) Dormant share in the critic: mean over seeds.
    plt.figure(figsize=(8, 5))
    for (mode, rr), rs in sorted(groups.items()):
        if mode == "fixed" and rr == 1:
            continue
        dms = [r["dormant"] for r in rs if r["dormant"].size > 0]
        if not dms:
            continue
        n = min(len(d) for d in dms)
        steps = dms[0]["step"][:n]
        mean = np.mean([d["critic"][:n] for d in dms], axis=0)
        plt.plot(steps, mean, color=COLORS.get(mode, "gray"), linestyle=STYLES.get(rr, "-"),
                 label=f"{mode} RR={rr}")
    plt.xlabel("Environment steps")
    plt.ylabel("Dormant share (critic)")
    plt.title(f"Dormant neurons: {args.task}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(f"plots/dormant_{args.task}.png", dpi=150, bbox_inches="tight")

    # Print a table for the report.
    print(f"\nFinal return (mean of last {LAST_N} evals), {args.task}")
    print(f"{'mode':<10}{'RR':>4}{'seeds':>7}{'mean':>9}{'stderr':>9}   per seed")
    for mode, rr, n, m, se, finals in table:
        per_seed = ", ".join(f"{f:.0f}" for f in finals)
        print(f"{mode:<10}{rr:>4}{n:>7}{m:>9.1f}{se:>9.1f}   {per_seed}")
    print("\nSaved plots to the plots folder.")


if __name__ == "__main__":
    main()
