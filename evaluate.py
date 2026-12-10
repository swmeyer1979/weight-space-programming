"""Evaluate a policy on MinAtar Breakout. Post's Exp 5 settings by default.

usage: evaluate.py <weights.npz | random> [--episodes 1000] [--max-steps 10000]
                   [--sticky 0.1] [--out results/name.json]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from minatar import Environment

from policy import MLP

_policy = None
_cfg = None


def _init(weights, sticky, max_steps):
    global _policy, _cfg
    _policy = None if weights == "random" else MLP(weights)
    _cfg = (sticky, max_steps)


def _episode(seed):
    sticky, max_steps = _cfg
    env = Environment("breakout", sticky_action_prob=sticky)
    env.seed(seed)
    env.reset()
    rng = np.random.RandomState(10_000_000 + seed)
    ret, steps, done = 0, 0, False
    while not done and steps < max_steps:
        a = int(rng.randint(6)) if _policy is None else _policy.act(env.state())
        r, done = env.act(a)
        ret += r
        steps += 1
    return ret, steps, bool(done)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--sticky", type=float, default=0.1)
    ap.add_argument("--out")
    args = ap.parse_args()

    t0 = time.time()
    with Pool(os.cpu_count(), initializer=_init,
              initargs=(args.weights, args.sticky, args.max_steps)) as pool:
        rows = pool.map(_episode, range(args.episodes), chunksize=4)
    rets = np.array([r[0] for r in rows], dtype=float)
    steps = np.array([r[1] for r in rows])
    died = np.array([r[2] for r in rows])
    res = {
        "policy": args.weights,
        "episodes": args.episodes,
        "sticky": args.sticky,
        "max_steps": args.max_steps,
        "mean_return": float(rets.mean()),
        "sem": float(rets.std(ddof=1) / np.sqrt(len(rets))),
        "median_return": float(np.median(rets)),
        "min_return": float(rets.min()),
        "max_return": float(rets.max()),
        "mean_steps": float(steps.mean()),
        "frac_survived_to_cap": float((~died).mean()),
        "total_env_steps": int(steps.sum()),
        "wall_seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(res, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
