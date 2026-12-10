"""Trace deaths: what happened in the final flight (since last paddle bounce)."""
import sys, collections
import numpy as np
from minatar import Environment
from policy import MLP

pol = MLP(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 300
stats = collections.Counter(); examples = []
for seed in range(N):
    env = Environment("breakout", sticky_action_prob=0.1); env.seed(seed); env.reset()
    flight = []; done = False; steps = 0
    while not done and steps < 10000:
        e = env.env
        a = pol.act(env.state())
        rec = dict(bx=e.ball_x, by=e.ball_y, tx=e.last_x, ty=e.last_y, p=e.pos, want=a)
        r, done = env.act(a)
        rec["got"] = env.last_action
        if rec["by"] == 8 and rec["ty"] == 8:   # paddle bounce frame starts a new flight
            flight = []
        flight.append(rec); steps += 1
    if not done:
        stats["survived"] += 1; continue
    dev = [i for i, f in enumerate(flight) if f["want"] != f["got"]]
    turn_row = min(f["by"] for f in flight)
    stats[f"deviations_in_final_flight={min(len(dev),3)}"] += 1
    stats[f"turn_row={turn_row}"] += 1
    if dev:
        stats[f"last_deviation_steps_before_death={min(len(flight)-1-dev[-1], 6)}"] += 1
        f = flight[dev[-1]]
        stats[f"dev_kind want={f['want']} got={f['got']}"] += 1
    stats[f"flight_len={len(flight)}"] += 1
    if len(examples) < 6:
        examples.append((seed, len(dev), [(f["bx"], f["by"], f["p"], f["want"], f["got"]) for f in flight]))
for k in sorted(stats): print(f"{k}: {stats[k]}")
for s, nd, fl in examples:
    print(f"seed {s} deviations {nd}: (bx,by,paddle,want,got)"); print("  ", fl)
