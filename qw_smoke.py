import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qw, mlx.core as mx
model, tok = qw.load_model()
lin = qw.mlp_out(model, 15)
print("down_proj", lin.weight.shape, lin.weight.dtype, "layers", len(model.language_model.model.layers))
items = qw.subset(qw.gsm8k("train"), 8, seed=123)
ps = [qw.prompt_ids(tok, it["question"]) for it in items]
print("prompt tail:", repr(tok.decode(ps[0][-12:])))
rows, st = qw.generate(model, tok, ps, max_tokens=1024, seed=0)
print(st, "peak GB", round(mx.get_peak_memory()/1e9, 2))
print(qw.score(rows, items))
for o in rows[:2]:
    print("-----", o["n_tokens"], o["hit_limit"], o["pred"], o["gold"]); print(o["text"][:700]); print("...TAIL:", o["text"][-300:])
