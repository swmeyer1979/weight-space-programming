"""Generate + score on a GSM8K subset. usage: see argparse."""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
import qw

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="train"); ap.add_argument("--n", type=int, default=32)
ap.add_argument("--subset-seed", type=int, default=0); ap.add_argument("--gen-seed", type=int, default=0)
ap.add_argument("--cap", type=int, default=4096); ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--edit"); ap.add_argument("--no-thinking", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()

model, tok = qw.load_model(a.edit)
items = qw.subset(qw.gsm8k(a.split), a.n, a.subset_seed)
rows, secs, toks = [], 0.0, 0
for i in range(0, len(items), a.batch):
    chunk = items[i:i + a.batch]
    ps = [qw.prompt_ids(tok, it["question"], thinking=not a.no_thinking) for it in chunk]
    r, st = qw.generate(model, tok, ps, max_tokens=a.cap, seed=a.gen_seed + i)
    rows += r; secs += st["seconds"]; toks += st["gen_tokens"]
    print(f"batch {i // a.batch}: {st}", flush=True)
summary = qw.score(rows, items)
summary.update(split=a.split, subset_seed=a.subset_seed, gen_seed=a.gen_seed, cap=a.cap, edit=a.edit,
               thinking=not a.no_thinking, seconds=round(secs, 1), tps=round(toks / secs, 1),
               peak_gb=round(mx.get_peak_memory() / 1e9, 2))
for o, it in zip(rows, items):
    o["question"] = it["question"]
qw.save(a.out, {"summary": summary, "rows": rows})
print(summary)
