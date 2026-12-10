# Doubt dial demo

Start the server (loads two copies of Qwen3.5-0.8B, about 3.5 GB, 20 seconds):

    cd ~/Projects/weight-space-programming
    .venv/bin/python -I demo/server.py

Open http://127.0.0.1:8765. Pick a problem, set each panel's dial, press Run both.

- Dial: ×1 original model, ×0 doubt removed, negative = doubt reversed,
  ×2 and ×3 = doubt amplified.
- Amber lines open with doubt ("Wait", "Is it", "Maybe" ...).
- Green = the right answer. The outlined one is its first appearance.
- The problem list is the 100 held-out problems. Each is tagged with how the
  original and the ×-5 model did in the sweep, for picking demo problems.

Recording notes

- Single runs are random. One run can go against the sweep (problem #66, seed 0:
  the original model finished correctly). Try a few seeds; say on camera that
  the chart is the evidence and the demo is an illustration.
- Close other GPU work first. With the sweep running, each panel streams about
  10 tokens per second; alone it is several times faster.

Results chart: `.venv/bin/python -I dial_report.py`, then serve the folder
(`.venv/bin/python -m http.server 8766`) and open
http://127.0.0.1:8766/results/dial_chart.html. Opening the file directly
works in a normal browser.
