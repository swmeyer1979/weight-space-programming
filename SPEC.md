# Spec: hand-written weights for MinAtar Breakout

Source: Takehi et al., "Sparks of Weight-Space Programming" (Nov 2026), Exp 5.
https://rikiyat.github.io/blog/weight-space-programming/

## Objective

Test whether an LLM (Claude Fable 5.2, this session) can write the weights of a
small policy network by reasoning from the game rules, with no training.

## Model

MLP 400 -> 32 -> 32 -> 6, tanh, biases. 14,086 parameters, all starting at zero.
Input: MinAtar Breakout native state, 10x10x4 (paddle, ball, trail, brick),
flattened as `state.reshape(-1)`, index `(y*10 + x)*4 + channel`.
Output: 6 logits over MinAtar actions (n, l, u, r, d, f). Action = argmax.

Deviation from the post: post used 600 inputs (6 remapped channels shared across
three games). This run uses Breakout's native 4 channels.

## Protocol

1. Author reads the MinAtar Breakout source and wrapper. Allowed in the post.
2. Author writes `build_weights.py`. Python materializes numbers from rules the
   author derived by hand. No optimizer, no loss, no search over parameters.
3. Before freeze: zero environment steps, zero network forward passes.
4. Freeze: save `weights_v0.npz`, record sha256 + timestamp in `FREEZE.log`.
5. Evaluate v0. Any later revision is a new version, and the log records how
   many evaluation batches the author saw before writing it.

## Evaluation

Post's Exp 5 settings: 1,000 episodes, sticky action probability 0.1, cap of
10,000 steps per episode. Metric: mean episode return (bricks broken).
Seeds 0..999, one per episode, set through `Environment.seed` then `reset`.

Comparators:
- Uniform random policy, same seeds.
- PPO on the same architecture, trained locally with a fixed small budget.
- Post's reported numbers (PPO-100M 15.8, PPO-500M 25.3, Astra 517.4), for
  context only. Different input layout, so not a like-for-like comparison.

## Files

- `build_weights.py`  writes `weights_v0.npz`
- `policy.py`         numpy forward pass
- `evaluate.py`       parallel evaluation, writes `results/*.json`
- `ppo_baseline.py`   learned comparator
- `FREEZE.log`        hashes and feedback counts per version

## Acceptance criteria

- v0 hash logged before the first evaluation run.
- 1,000-episode result for v0 and random written to `results/`.
- Report states the v0 score as measured, whatever it is.

## Risks

- Index layout bug gives a near-zero score. Reported as the v0 result if so.
- Sticky actions can cause a miss when the paddle changes direction late.
- Return prediction while the ball is among the bricks is a guess.
- The author has read about MinAtar before. "Zero-shot" means no rollouts and
  no gradients in this session. It does not mean no prior knowledge.
