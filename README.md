# Weight-space experiments on a MacBook

Three small experiments in editing neural network weights by hand, run on one
Apple M4 Pro laptop. Every result here comes from a protocol written and frozen
before the test it reports. The freeze logs record the hashes.

Video walkthrough: [I Turned an AI's Self-Doubt Up and Down](https://youtube.com/watch?v=hRE_PWlrx4E) (public December 16, 2026)

## 1. Doubt dial (Qwen3.5-0.8B)

Small reasoning models often talk themselves out of answers they already have.
This experiment finds the direction in the model's hidden state that precedes
self-doubt ("Wait," "Hmm," "Let me check") and scales it inside the weights.

- **Direction:** mean residual after layer 18 at the start of doubt lines minus
  the mean at other line starts (`qw_direction.py`).
- **Edit:** for the 64 FFN down-projection columns in layers 17 and 18 that
  align most with that direction, `W[:, j] <- W[:, j] - s * d (d . W[:, j])`.
  131,072 weights, 0.016% of the model (`build_edit.py`). Doubt gain `g = 1 - s`.
- **Test:** 100 GSM8K test problems (subset seed 0), one sample each, 4,096
  token cap, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5.

| Doubt gain | Correct | Finished wrong | Never finished | Doubt lines / 1k tokens |
|---|---:|---:|---:|---:|
| ×2 | 3 | 1 | 96 | 17.66 |
| ×1 (original) | 13 | 0 | 87 | 13.33 |
| ×0 | 20 | 1 | 79 | 9.61 |
| ×-2 | 43 | 3 | 54 | 4.72 |
| ×-5 (frozen edit) | 51 | 5 | 44 | 2.39 |
| ×-9 | 54 | 6 | 40 | 1.62 |

The ×-5 edit (`edits/final_v1.npz`) was chosen on GSM8K train problems and frozen
before the held-out run (`FREEZE-qwen.log`). Against the original on the same
100 problems: exact McNemar p = 7e-11. Adjacent settings: ×1 vs ×0 p = 0.09;
×-5 vs ×-9 p = 0.70. Tokens per correct answer: 29,174 original, 5,788 at ×-5.
In 63% of the original's stuck runs (50 of 79 checkable), the correct answer had
already appeared (`qw_knewit.py`).

Limits: one model, one benchmark, one sample per problem; each share carries
roughly ±10 points. Effects with thinking mode off were not measured.

## 2. Breakout by hand (MinAtar)

A 14,086-parameter policy network for MinAtar Breakout with every weight
written by hand (`build_weights_v2.py`), no gradient training. Mean return over
1,000 episodes (sticky actions 0.1, 10,000 step cap):

| Policy | Mean return |
|---|---:|
| Random | 0.47 |
| PPO, 10M steps (`ppo_baseline.py`) | 5.77 |
| Hand-written v0 | 166.1 |
| Hand-written v2 | 507.0 (70.4% survive to the cap) |

The PPO baseline is a small, untuned run included for scale. It is not a claim
about reinforcement learning in general. `FREEZE.log` records what feedback was
seen before each version was frozen.

## 3. Loop repair

The doubt dial at ×-5 is the same edit as the loop repair result: 13% to 51%
correct on held-out problems, never finished 87% to 44%.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B
.venv/bin/python dial_report.py            # summarize results/dial_g*.json
.venv/bin/python demo/server.py            # side-by-side demo at 127.0.0.1:8765
.venv/bin/python demo/render_replay.py     # footage replayed from the test logs (needs JetBrains Mono)
```

Model weights are not included. `MANIFEST.sha256` lists hashes for every file in
this repository; `shasum -a 256 -c MANIFEST.sha256` checks them.

## Prior work

- MIT CSAIL, *Sparks of Weight-Space Programming*: https://rikiyat.github.io/blog/weight-space-programming/
- Steering vectors for backtracking and uncertainty: arXiv 2506.18167
- Reasoning models know when they are right: arXiv 2504.05419
- Suppressing self-checking in reasoning models: arXiv 2602.03485, 2603.12372, 2610.18862

This repository reproduces and extends that work. The two-way permanent edit
with the full outcome split did not appear in the literature search. That is
a statement about the search. It makes no priority claim.

## License

Code: MIT (see `LICENSE`). Edit files are derived from Qwen3.5-0.8B
(Apache-2.0) and GSM8K data is MIT; see `NOTICE`.
