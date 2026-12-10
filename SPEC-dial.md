# Spec: the doubt dial

Builds on SPEC-qwen.md. Same model, same frozen direction and columns
(`edits/final_v1.npz`: layers 17 and 18, 64 columns each). Only the scale moves.

## Objective

1. Measure how Qwen3.5-0.8B's math results change as its doubt is turned up and
   down with one weight edit.
2. A live demo that runs two dial settings side by side on one problem, for video.

## The dial

Edit rule: `W[:, j] <- W[:, j] - s * d (d . W[:, j])` for the chosen columns.
After the edit, those columns' push along the doubt direction is `(1 - s)` times
the original. Call `g = 1 - s` the doubt gain.

| gain g | scale s | meaning |
|---|---|---|
| 2 | -1 | doubled |
| 1 | 0 | base model |
| 0 | 1 | removed |
| -2 | 3 | reversed, 2x |
| -5 | 6 | reversed, 5x (the frozen edit) |
| -9 | 10 | reversed, 9x |

## Sweep

- Same 100 GSM8K test problems as the held-out run (subset seed 0), same
  sampling, seeds, cap 4,096. Reuse g=1 and g=-5 results already on disk.
- New runs: g = 2, 0, -2, -9.
- Every point is reported. The sweep describes the curve; nothing is picked from it.
- Deviation from the earlier proposal: 100 problems instead of 300, to keep
  the run near one hour on this machine.

## Metrics per gain

Three-way outcome per problem, sums to 100%:
- correct: finished thinking, final answer right
- confident wrong: finished thinking, final answer wrong
- spiral: hit the token cap without finishing

Plus: mean tokens, doubt openers per 1,000 tokens, and "knew it": share of
spiral runs whose thinking contained the right answer.

"Caught mistakes" from the proposal is replaced by confident wrong. It is
measured directly; caught mistakes would need a judgment of the text.

## Demo

- `demo/server.py`: Python standard library HTTP server, server-sent events.
  Loads the model twice (about 3.5 GB). Each copy holds its own gain. Generation
  alternates one token per side so both stream at the same pace.
- `demo/index.html`: problem picker (GSM8K test), two gain sliders, two panels.
  Doubt openers highlighted. The first place the right answer appears is
  marked. Live counters: tokens, doubt openers, finished or not.
- Runs on localhost only. No new dependencies.

## Acceptance

- Sweep JSON for all six gains in `results/dial_*.json` and a summary table.
- Chart of the three outcomes against gain.
- Demo streams two panels in the browser pane with correct gains (checked by
  comparing a demo run against the batch code at the same seed is out of
  scope; checked instead by confirming the server applies the same edit math,
  and by a visible behavior difference).

## Risks

- One sample per problem; 95% intervals on a 100-problem share are about ±10 points.
- Demo uses its own sampling loop, so outputs differ from the sweep runs.
- Doubled doubt runs are slow (nearly every run goes to the cap).

## Brand pass (Sam on AI), requested 2026-12-09

Sources: `~/Projects/concierge/branding/sam-on-ai/brand-spec.md` (wordmark, type,
no shadows or glows, no AI iconography) and the current video palette in
`~/Projects/yt-author/scripts/shorts_mobile_layout.py` (dark/cream/cyan; v18
splash spec adds red).

- Surfaces: bg `#101517`, panel `#1c2428`, divider `#344147`. Text cream `#f5f1e6`, mute `#6B7280`.
- Accents: cyan `#69dbe5` (right answer, controls), red `#E11D2E` (doubt lines, wordmark cursor only).
- Wordmark `SAM ON AI▮` in JetBrains Mono 800 with red block. Signature line
  "Production or it didn't happen." Model text in JetBrains Mono.
- No shadows, glows, gradients, or AI icons. No em dashes in visible copy.
- Chart marks (dataviz validator, dark, surface `#101517`): correct `#2fa8b4`,
  wrong `#E11D2E`, never finished `#b98a2c`. All checks pass; the red/gold pair
  sits in the 6-8 CVD band, covered by direct labels, 2px gaps, legend and table.
- Applies to `demo/index.html` and `demo/chart_template.html`. Behavior unchanged.
