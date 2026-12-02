"""
Speed test for SAC / SR-SAC on the DeepMind Control Suite.

What this script does:
    1. Trains a simple SAC agent on one DMC task (default: hopper-stand).
    2. Measures how fast the environment and the network updates run.
    3. Measures the share of dormant neurons in the critic every few updates.
    4. Optionally resets the networks every K updates (this is SR-SAC).
    5. Prints an estimate of how long the full experiment will take.

Example:
    python speed_test.py --steps 10000 --rr 1
    python speed_test.py --steps 5000 --rr 4 --reset_every 5000
"""

import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dm_control import suite

# Environment wrapper

class DMCEnv:
    """Small wrapper so a DMC task looks like a simple gym-style env."""

    def __init__(self, domain, task, seed):
        self.env = suite.load(domain, task, task_kwargs={"random": seed})
        spec = self.env.action_spec()
        self.act_dim = spec.shape[0]
        self.act_low = spec.minimum
        self.act_high = spec.maximum
        obs_spec = self.env.observation_spec()
        self.obs_dim = sum(int(np.prod(v.shape)) for v in obs_spec.values())

    def _flat(self, time_step):
        # DMC gives a dict of observations, so we join them into one vector.
        parts = [np.asarray(v, dtype=np.float32).ravel() for v in time_step.observation.values()]
        return np.concatenate(parts)

    def reset(self):
        return self._flat(self.env.reset())

    def step(self, action):
        time_step = self.env.step(action)
        obs = self._flat(time_step)
        reward = time_step.reward or 0.0
        done = time_step.last()
        return obs, reward, done


# Replay buffer

class ReplayBuffer:
    """Stores all past transitions. Resets never clear this buffer."""

    def __init__(self, obs_dim, act_dim, size):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.act = np.zeros((size, act_dim), dtype=np.float32)
        self.rew = np.zeros((size, 1), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.max_size = size

    def add(self, o, a, r, o2):
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.rew[self.ptr] = r
        self.next_obs[self.ptr] = o2
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size, device):
        idx = np.random.randint(0, self.size, size=batch_size)
        to_t = lambda x: torch.as_tensor(x[idx], device=device)
        return to_t(self.obs), to_t(self.act), to_t(self.rew), to_t(self.next_obs)

# Networks

def mlp(in_dim, out_dim, hidden=256):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class Actor(nn.Module):
    """Outputs a squashed Gaussian action in [-1, 1]."""

    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim)

    def forward(self, obs):
        mu, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -5, 2)
        std = log_std.exp()
        noise = torch.randn_like(mu)
        pre_tanh = mu + std * noise
        action = torch.tanh(pre_tanh)
        # Log prob with the tanh correction.
        log_prob = (-0.5 * noise.pow(2) - log_std - 0.5 * np.log(2 * np.pi)).sum(-1, keepdim=True)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(-1, keepdim=True)
        return action, log_prob, torch.tanh(mu)


class Critic(nn.Module):
    """Two Q networks (double Q trick)."""

    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1)
        self.q2 = mlp(obs_dim + act_dim, 1)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


# Dormant neurons (idea from Sokar et al., 2023)

@torch.no_grad()
def dormant_fraction(model, inputs, tau):
    """
    Share of ReLU neurons in `model` that are dormant.

    For each neuron: score = mean |activation| / mean over the layer of mean |activation|.
    A neuron is dormant if its score is <= tau.
    """
    activations = []
    hooks = [m.register_forward_hook(lambda m, i, o: activations.append(o))
            for m in model.modules() if isinstance(m, nn.ReLU)]
    model(*inputs)
    for h in hooks:
        h.remove()

    dormant, total = 0, 0
    for act in activations:
        per_neuron = act.abs().mean(dim=0)              # mean over the batch
        score = per_neuron / (per_neuron.mean() + 1e-9)  # normalize by the layer
        dormant += (score <= tau).sum().item()
        total += score.numel()
    return dormant / total


# SAC agent

class SAC:
    def __init__(self, obs_dim, act_dim, device, lr=3e-4, gamma=0.99, tau=0.005):
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.device, self.lr, self.gamma, self.tau = device, lr, gamma, tau
        self.target_entropy = -act_dim
        self.build()

    def build(self):
        """Create fresh networks and optimizers. Also used for a reset."""
        self.actor = Actor(self.obs_dim, self.act_dim).to(self.device)
        self.critic = Critic(self.obs_dim, self.act_dim).to(self.device)
        self.critic_target = Critic(self.obs_dim, self.act_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.lr)

    def reset(self):
        # SR-SAC: forget all weights, but the replay buffer is kept outside this class.
        self.build()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        obs = torch.as_tensor(obs, device=self.device).unsqueeze(0)
        action, _, mean_action = self.actor(obs)
        out = mean_action if deterministic else action
        return out.squeeze(0).cpu().numpy()

    def update(self, batch):
        obs, act, rew, next_obs = batch
        alpha = self.log_alpha.exp().detach()

        # Critic update.
        with torch.no_grad():
            next_act, next_logp, _ = self.actor(next_obs)
            tq1, tq2 = self.critic_target(next_obs, next_act)
            # DMC tasks have no terminal states, so we always bootstrap.
            target = rew + self.gamma * (torch.min(tq1, tq2) - alpha * next_logp)
        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # Actor update.
        new_act, logp, _ = self.actor(obs)
        q1, q2 = self.critic(obs, new_act)
        actor_loss = (alpha * logp - torch.min(q1, q2)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # Temperature (alpha) update.
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # Slowly move the target network toward the critic.
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)


# Main loop

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="hopper-stand", help="domain-task, e.g. walker-run")
    parser.add_argument("--steps", type=int, default=10000, help="environment steps")
    parser.add_argument("--rr", type=int, default=1, help="replay ratio: updates per env step")
    parser.add_argument("--reset_every", type=int, default=0, help="reset every K updates (0 = no reset)")
    parser.add_argument("--start_steps", type=int, default=1000, help="random actions before training")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--dormant_every", type=int, default=2000, help="measure dormant share every N updates")
    parser.add_argument("--dormant_tau", type=float, default=0.025, help="score threshold for a dormant neuron")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cpu or mps")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = torch.device(args.device)

    domain, task = args.task.split("-", 1)
    env = DMCEnv(domain, task, args.seed)
    agent = SAC(env.obs_dim, env.act_dim, device)
    buffer = ReplayBuffer(env.obs_dim, env.act_dim, args.steps)

    print(f"Task: {args.task} | obs dim {env.obs_dim} | act dim {env.act_dim}")
    print(f"Steps: {args.steps} | RR: {args.rr} | reset every: {args.reset_every or 'never'} | device: {device}")

    env_time, update_time = 0.0, 0.0
    num_updates, num_resets = 0, 0
    obs = env.reset()
    ep_return, ep_count = 0.0, 0
    start = time.time()

    for step in range(1, args.steps + 1):
        # 1) Act in the environment.
        t0 = time.time()
        if step <= args.start_steps:
            action = np.random.uniform(env.act_low, env.act_high).astype(np.float32)
        else:
            action = agent.act(obs)
        next_obs, reward, done = env.step(action)
        env_time += time.time() - t0

        buffer.add(obs, action, reward, next_obs)
        obs = next_obs
        ep_return += reward
        if done:
            ep_count += 1
            print(f"  step {step:>7} | episode {ep_count:>3} | return {ep_return:7.1f}")
            obs = env.reset()
            ep_return = 0.0

        # 2) Update the networks RR times.
        if step > args.start_steps:
            t0 = time.time()
            for _ in range(args.rr):
                agent.update(buffer.sample(args.batch_size, device))
                num_updates += 1

                # 3) Measure dormant neurons in the critic.
                if num_updates % args.dormant_every == 0:
                    o, a, _, _ = buffer.sample(1024, device)
                    frac = dormant_fraction(agent.critic, (o, a), args.dormant_tau)
                    print(f"  update {num_updates:>8} | dormant share (critic): {frac:.3f}")

                # 4) SR-SAC reset: new weights, same buffer.
                if args.reset_every and num_updates % args.reset_every == 0:
                    o, a, _, _ = buffer.sample(1024, device)
                    before = dormant_fraction(agent.critic, (o, a), args.dormant_tau)
                    agent.reset()
                    after = dormant_fraction(agent.critic, (o, a), args.dormant_tau)
                    num_resets += 1
                    print(f"  RESET #{num_resets} at update {num_updates} | dormant share {before:.3f} -> {after:.3f}")
            update_time += time.time() - t0

    total = time.time() - start

    # Speed report
    env_per_step = env_time / args.steps
    upd_per_update = update_time / max(num_updates, 1)
    print("\n===== Speed report =====")
    print(f"Total time:          {total:8.1f} s")
    print(f"Env steps per sec:   {args.steps / env_time:8.1f}")
    print(f"Updates per sec:     {num_updates / max(update_time, 1e-9):8.1f}  ({num_updates} updates)")

    print("\nEstimated time for ONE run (one task, one seed):")
    for steps in (100_000, 200_000):
        for rr in (1, 4, 16):
            est = steps * env_per_step + steps * rr * upd_per_update
            print(f"  {steps // 1000:>3}k steps, RR={rr:>2}: {est / 3600:6.2f} h")

    # 2 tasks x 2 methods x 3 seeds, summed over RR = 1, 4, 16.
    for steps in (100_000, 200_000):
        one_set = sum(steps * env_per_step + steps * rr * upd_per_update for rr in (1, 4, 16))
        print(f"Main experiment, {steps // 1000}k steps (2 tasks x 2 methods x 3 seeds x RR 1/4/16): "
              f"{12 * one_set / 3600:6.1f} h if run one after another")


if __name__ == "__main__":
    main()
