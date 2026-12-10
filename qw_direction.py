"""Read the contrast file. Print where the doubt direction lives and which FFN neurons write it."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mlx.core as mx
import qw
z = np.load(sys.argv[1]); REF = int(sys.argv[2]) if len(sys.argv) > 2 else 23
def mean(kind, cls, groups=(0, 1)):
    return sum(z[f"{kind}_{g}_{cls}"] for g in groups) / sum(z[f"n_{g}_{cls}"] for g in groups)
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
d = mean("resid", 1) - mean("resid", 0)                        # [24, 1024]
dh = [mean("resid", 1, (g,)) - mean("resid", 0, (g,)) for g in (0, 1)]
allm = (mean("resid", 1) + mean("resid", 0)) / 2
print("n doubt", int(z["n_0_1"] + z["n_1_1"]), "n other", int(z["n_0_0"] + z["n_1_0"]))
print("layer | |d|/|mean| | split-half cos | cos with d_ref")
ref = unit(d[REF])
for L in range(24):
    print(f"{L:5d} | {np.linalg.norm(d[L]) / np.linalg.norm(allm[L]):.3f} | {float(unit(dh[0][L]) @ unit(dh[1][L])):.3f} | {float(unit(d[L]) @ ref):.3f}")
model, tok = qw.load_model()
tm = model.language_model.model
E = tm.embed_tokens.weight
def logits(v): return np.array((tm.norm(mx.array(v)[None].astype(E.dtype)) @ E.T)[0].astype(mx.float32))
dl = logits(mean("resid", 1)[23]) - logits(mean("resid", 0)[23])
top = np.argsort(-dl)[:25]; bot = np.argsort(dl)[:25]
print("final-layer logit shift, doubt minus other. UP:", [tok.decode([int(i)]) for i in top])
print("DOWN:", [tok.decode([int(i)]) for i in bot])
da = mean("acts", 1) - mean("acts", 0)                         # [24, 3584]
print(f"\nFFN write onto d_ref (layer {REF} direction). layer | total | top64 sum | top64 share of positive mass")
rows = []
for L in range(24):
    W = np.array(qw.mlp_out(model, L).weight.astype(mx.float32))     # [1024, 3584]
    c = da[L] * (ref @ W)                                             # per-neuron write along ref
    order = np.argsort(-c)
    pos = c[c > 0].sum()
    rows.append((L, c.sum(), c[order[:64]].sum(), c[order[:64]].sum() / pos))
    print(f"{L:5d} | {c.sum():7.3f} | {c[order[:64]].sum():7.3f} | {rows[-1][3]:.2f}")
print("separation along d_ref at layer REF:", float(d[REF] @ ref))
