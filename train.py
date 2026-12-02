"""
Train SAC, SR-SAC (fixed reset), or SR-SAC with adaptive reset on one DMC task.

Results are saved to a folder so they can be plotted later:
  results/<task>_<mode>_rr<RR>_s<seed>/
    config.json   - the settings of this run
    eval.csv      - step, average evaluation score
    dormant.csv   - update, step, dormant share in critic and actor
    resets.csv    - when each reset happened, dormant share before and after

Examples:
  python train.py --task hopper-stand --rr 1  --mode none
  python train.py --task hopper-stand --rr 16 --mode none
  python train.py --task hopper-stand --rr 16 --mode fixed --reset_every 200000
  python train.py --task hopper-stand --rr 16 --mode adaptive --threshold 0.2
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from speed_test import DMCEnv, ReplayBuffer, SAC, dormant_fraction


def evaluate(agent, env, episodes):
    """Run full episodes with the mean action (no noise) and return the average score."""
    total = 0.0
    for _ in range(episodes):
        obs, done = env.reset(), False
        while not done:
            obs, reward, done = env.step(agent.act(obs, deterministic=True))
            total += reward
    return total / episodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="hopper-stand")
    p.add_argument("--steps", type=int, default=100000, help="environment steps")
    p.add_argument("--rr", type=int, default=1, help="replay ratio: updates per env step")
    p.add_argument("--mode", default="none", choices=["none", "fixed", "adaptive"],
                   help="none = SAC, fixed = SR-SAC, adaptive = my method")
    p.add_argument("--reset_every", type=int, default=200000, help="fixed mode: reset every K updates")
    p.add_argument("--threshold", type=float, default=None, help="adaptive mode: reset when dormant share > threshold")
    p.add_argument("--check_every", type=int, default=5000, help="adaptive mode: check dormant share every N updates")
    p.add_argument("--min_gap", type=int, default=50000, help="adaptive mode: at least N updates between resets")
    p.add_argument("--dormant_tau", type=float, default=0.025)
    p.add_argument("--log_dormant_every", type=int, default=5000, help="log dormant share every N updates")
    p.add_argument("--eval_every", type=int, default=10000, help="evaluate every N env steps")
    p.add_argument("--eval_episodes", type=int, default=5)
    p.add_argument("--start_steps", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    if args.mode == "adaptive" and args.threshold is None:
        raise SystemExit("Adaptive mode needs --threshold")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    # Output folder for this run.
    run_name = f"{args.task}_{args.mode}_rr{args.rr}_s{args.seed}"
    run_dir = os.path.join(args.out, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    eval_file = open(os.path.join(run_dir, "eval.csv"), "w", newline="")
    dormant_file = open(os.path.join(run_dir, "dormant.csv"), "w", newline="")
    reset_file = open(os.path.join(run_dir, "resets.csv"), "w", newline="")
    eval_log, dormant_log, reset_log = csv.writer(eval_file), csv.writer(dormant_file), csv.writer(reset_file)
    eval_log.writerow(["step", "score"])
    dormant_log.writerow(["update", "step", "critic", "actor"])
    reset_log.writerow(["update", "step", "critic_before", "critic_after"])

    domain, task = args.task.split("-", 1)
    env = DMCEnv(domain, task, args.seed)
    eval_env = DMCEnv(domain, task, args.seed + 1000)
    agent = SAC(env.obs_dim, env.act_dim, device)
    buffer = ReplayBuffer(env.obs_dim, env.act_dim, args.steps)

    print(f"Run: {run_name}")
    obs = env.reset()
    num_updates, last_reset = 0, 0
    start = time.time()

    for step in range(1, args.steps + 1):
        # 1) Collect one step of data.
        if step <= args.start_steps:
            action = np.random.uniform(env.act_low, env.act_high).astype(np.float32)
        else:
            action = agent.act(obs)
        next_obs, reward, done = env.step(action)
        buffer.add(obs, action, reward, next_obs)
        obs = env.reset() if done else next_obs

        # 2) Update the networks RR times.
        if step > args.start_steps:
            for _ in range(args.rr):
                agent.update(buffer.sample(args.batch_size, device))
                num_updates += 1

                # Log the dormant share from time to time.
                if num_updates % args.log_dormant_every == 0:
                    o, a, _, _ = buffer.sample(1024, device)
                    critic_d = dormant_fraction(agent.critic, (o, a), args.dormant_tau)
                    actor_d = dormant_fraction(agent.actor, (o,), args.dormant_tau)
                    dormant_log.writerow([num_updates, step, f"{critic_d:.4f}", f"{actor_d:.4f}"])

                # Decide whether to reset.
                do_reset = False
                if args.mode == "fixed" and num_updates % args.reset_every == 0:
                    do_reset = True
                elif (args.mode == "adaptive" and num_updates % args.check_every == 0
                      and num_updates - last_reset >= args.min_gap):
                    o, a, _, _ = buffer.sample(1024, device)
                    if dormant_fraction(agent.critic, (o, a), args.dormant_tau) > args.threshold:
                        do_reset = True

                # Reset: new random weights, same replay buffer.
                if do_reset:
                    o, a, _, _ = buffer.sample(1024, device)
                    before = dormant_fraction(agent.critic, (o, a), args.dormant_tau)
                    agent.reset()
                    after = dormant_fraction(agent.critic, (o, a), args.dormant_tau)
                    reset_log.writerow([num_updates, step, f"{before:.4f}", f"{after:.4f}"])
                    reset_file.flush()
                    last_reset = num_updates
                    print(f"  reset at step {step} (update {num_updates}), dormant {before:.3f} -> {after:.3f}")

        # 3) Evaluate.
        if step % args.eval_every == 0:
            score = evaluate(agent, eval_env, args.eval_episodes)
            eval_log.writerow([step, f"{score:.2f}"])
            eval_file.flush()
            dormant_file.flush()
            minutes = (time.time() - start) / 60
            print(f"  step {step:>7} | eval return {score:7.1f} | updates {num_updates} | {minutes:.1f} min")

    for f in (eval_file, dormant_file, reset_file):
        f.close()
    print(f"Done in {(time.time() - start) / 60:.1f} min. Results in {run_dir}")


if __name__ == "__main__":
    main()
