# Spec: weight edit to stop thinking loops in Qwen3.5-0.8B

Source: Takehi et al., "Sparks of Weight-Space Programming" (Nov 2026), Exp 8.
The post gives results and no method. The method here is this session's own.
The authors' logs repo and their edited model are not consulted.

## Objective

Test whether an LLM (Claude Fable 5.2, this session) can find what makes
Qwen3.5-0.8B loop in thinking mode and remove it by writing a small direct
edit to the weights. No gradients, no fine-tuning.

## Model

`Qwen/Qwen3.5-0.8B` (official repo, Apache-2.0), one 1.75 GB safetensors file.
24 layers, hidden 1024, FFN width 3584, hybrid Gated DeltaNet + attention.
Runtime: mlx-lm 0.32.2 on Apple Silicon, text only.

## Disk constraint

7.8 GB free at start. One model copy only. The edit is stored as a delta file
(`edits/*.npz`: layer, neuron indices, direction, scale) and applied in memory
at load. No second copy of the weights is written.

## Protocol

1. Reproduce: generate with thinking on for GSM8K train problems. Post's
   sampling: temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5.
   Measure how often generation hits the token cap, and what the text is
   doing when it does.
2. Token cap: the post used 32,768. This run fixes its cap from measured
   throughput, before any edit is evaluated, and records it below.
3. Analysis: record activations on practice text. Allowed tools: forward
   passes, statistics on activations, reading weights. Not allowed: gradients,
   optimizers, parameter search against eval score.
4. Edit: subtract a direction from a small set of FFN output columns
   (post's Exp 8 shape: 64 columns in each of two layers, 131,072 weights).
   Layers and columns are chosen from this run's own analysis.
5. Practice passes: each generation batch on train problems that informs the
   edit counts as one pass. `FREEZE-qwen.log` records the count.
6. Freeze: hash the delta file before the held-out evaluation.
7. Held-out evaluation, base vs edited, same problems and seeds.

## Data

- Practice: GSM8K train (7,473 problems). Only source of feedback.
- Held-out: GSM8K test, fixed random subset (seed 0). Size set from measured
  throughput and recorded below. Never used for analysis.

## Metrics

- Hit-limit rate: share of generations that reach the token cap.
- Accuracy: last number in the text after `</think>` equals the gold answer.
  A generation that never closes its thinking counts as wrong.
- Mean generated tokens.
- Side check: accuracy with thinking off, base vs edited, same problems. Shows
  whether the edit damaged anything outside the loop.

## Acceptance criteria

- Base loop rate measured and reported, whatever it is. If the base model does
  not loop under this runtime, the experiment stops there and says so.
- Delta hash logged before held-out evaluation.
- Held-out table for base and edited written to `results/qwen_*.json`.
- Results reported as measured, including a null or negative result.

## Risks

- MLX sampling may differ from the post's runtime, so loop rates may differ.
- Smaller token cap and subset than the post. Numbers will not match theirs.
- Presence penalty in mlx-lm uses a context window. Set to cover all output.
- A direction found on GSM8K train may not transfer.

## Settings fixed after throughput measurement

Measured on practice pass 1 (base, 32 train problems): 615 tokens/s at batch 32,
87.5% hit a 4,096 cap, 9.4% correct.

- Token cap: 4,096 (post: 32,768).
- Held-out set: 100 GSM8K test problems, subset seed 0, one sample each.
- Batch 32, generation seed 0.

## Outcome (2026-12-09)

- Edit: direction from the residual stream after layer 18 (doubt line openers
  minus other line openers), removed at 6x from 64 FFN output columns in each
  of layers 17 and 18. 131,072 weights. `edits/final_v1.npz`.
- Practice passes used: 5 (1 base, 4 edits), 32 train problems each.
- Held-out, 100 test problems: base 13% correct / 87% at cap. Edited 51% / 44%.
- Side check with thinking off: skipped at Sam's request. Effects outside
  thinking mode are unmeasured.
