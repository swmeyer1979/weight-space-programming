"""PPO comparator. Same actor architecture (400 -> 32 -> 32 -> 6, tanh).

One fixed configuration, no tuning. Saves actor checkpoints in the same npz
format as build_weights.py so evaluate.py scores them the same way.

usage: ppo_baseline.py --steps 10000000 --checkpoints 1000000,3000000,10000000
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from minatar import Environment

N_ENVS, T = 128, 64
GAMMA, LAM, CLIP, EPOCHS, MINIBATCHES = 0.99, 0.95, 0.2, 4, 4
LR, ENT, VF = 3e-4, 0.01, 0.5


def mlp(out):
    return nn.Sequential(nn.Linear(400, 32), nn.Tanh(),
                         nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, out))


def save(actor, path):
    l = [m for m in actor if isinstance(m, nn.Linear)]
    np.savez(path, **{f"{k}{i+1}": (m.weight if k == "W" else m.bias).detach().numpy().astype(np.float64)
                      for i, m in enumerate(l) for k in ("W", "b")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--checkpoints", default="1000000,3000000,10000000")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ckpts = sorted(int(c) for c in args.checkpoints.split(","))

    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    actor, critic = mlp(6), mlp(1)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=LR, eps=1e-5)

    envs = []
    for i in range(N_ENVS):
        e = Environment("breakout", sticky_action_prob=0.1)
        e.seed(1_000_000 + args.seed * 1000 + i)
        e.reset()
        envs.append(e)
    obs = np.stack([e.state().reshape(-1) for e in envs]).astype(np.float32)
    ep_ret = np.zeros(N_ENVS); recent = []
    steps, t0 = 0, time.time()

    while steps < args.steps:
        O = np.zeros((T, N_ENVS, 400), np.float32); A = np.zeros((T, N_ENVS), np.int64)
        LP = np.zeros((T, N_ENVS), np.float32); V = np.zeros((T + 1, N_ENVS), np.float32)
        R = np.zeros((T, N_ENVS), np.float32); D = np.zeros((T, N_ENVS), np.float32)
        for t in range(T):
            with torch.no_grad():
                o = torch.from_numpy(obs)
                dist = torch.distributions.Categorical(logits=actor(o))
                a = dist.sample()
                O[t], A[t], LP[t] = obs, a.numpy(), dist.log_prob(a).numpy()
                V[t] = critic(o).squeeze(-1).numpy()
            for i, e in enumerate(envs):
                r, done = e.act(int(A[t, i]))
                R[t, i], D[t, i] = r, done
                ep_ret[i] += r
                if done:
                    recent.append(ep_ret[i]); ep_ret[i] = 0
                    e.reset()
                obs[i] = e.state().reshape(-1)
        with torch.no_grad():
            V[T] = critic(torch.from_numpy(obs)).squeeze(-1).numpy()
        adv = np.zeros((T, N_ENVS), np.float32); last = 0
        for t in reversed(range(T)):
            delta = R[t] + GAMMA * V[t + 1] * (1 - D[t]) - V[t]
            last = delta + GAMMA * LAM * (1 - D[t]) * last
            adv[t] = last
        ret = adv + V[:T]
        b = [torch.from_numpy(x.reshape(T * N_ENVS, *x.shape[2:])) for x in (O, A, LP, adv, ret)]
        n = T * N_ENVS
        for _ in range(EPOCHS):
            perm = torch.randperm(n)
            for mb in perm.split(n // MINIBATCHES):
                o, a, lp, ad, rt = (x[mb] for x in b)
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                dist = torch.distributions.Categorical(logits=actor(o))
                ratio = (dist.log_prob(a) - lp).exp()
                pg = -torch.min(ratio * ad, ratio.clamp(1 - CLIP, 1 + CLIP) * ad).mean()
                vl = (critic(o).squeeze(-1) - rt).pow(2).mean()
                loss = pg + VF * vl - ENT * dist.entropy().mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                opt.step()
        prev, steps = steps, steps + n
        for c in ckpts:
            if prev < c <= steps:
                save(actor, f"ppo_{c // 1_000_000}M.npz")
                print(f"checkpoint {c} saved", flush=True)
        if (steps // n) % 20 == 0:
            m = np.mean(recent[-200:]) if recent else float("nan")
            print(f"steps={steps} train_return_last200={m:.1f} sps={steps / (time.time() - t0):.0f}", flush=True)


if __name__ == "__main__":
    main()
