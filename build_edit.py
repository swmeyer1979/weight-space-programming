"""Write a weight edit by hand-chosen rule. No optimizer.

Rule: take the doubt direction d (mean residual at doubt line-starts minus mean
at other line-starts, after layer REF). In each chosen layer, find the K FFN
neurons that write the most along d when the model doubts (activation
difference times the neuron's output weight projected on d). Remove d from the
output weights of those neurons, times SCALE.

usage: build_edit.py <contrast.npz> <out.npz> --ref 18 --layers 17,18 --k 64 --scale 1.0
"""
import argparse, hashlib, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mlx.core as mx
import qw

ap = argparse.ArgumentParser()
ap.add_argument("contrast"); ap.add_argument("out")
ap.add_argument("--ref", type=int, default=18); ap.add_argument("--layers", default="17,18")
ap.add_argument("--k", type=int, default=64); ap.add_argument("--scale", type=float, default=1.0)
a = ap.parse_args()
z = np.load(a.contrast)
mean = lambda kind, c: (z[f"{kind}_0_{c}"] + z[f"{kind}_1_{c}"]) / (z[f"n_0_{c}"] + z[f"n_1_{c}"])
d = (mean("resid", 1) - mean("resid", 0))[a.ref]; d = d / np.linalg.norm(d)
da = mean("acts", 1) - mean("acts", 0)
model, _ = qw.load_model()
out = {"layers": np.array([int(x) for x in a.layers.split(",")])}
n_w = 0
for L in out["layers"]:
    W = np.array(qw.mlp_out(model, int(L)).weight.astype(mx.float32))
    c = da[L] * (d @ W)
    idx = np.sort(np.argsort(-c)[:a.k])
    out[f"idx_{L}"] = idx; out[f"dir_{L}"] = d.astype(np.float32); out[f"scale_{L}"] = np.float32(a.scale)
    n_w += idx.size * W.shape[0]
    print(f"layer {L}: {a.k} neurons carry {c[idx].sum():.3f} of doubt-write {c[c > 0].sum():.3f}")
np.savez(a.out, **out)
h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
print(f"{a.out} weights_touched={n_w} ({100 * n_w / 0.8e9:.4f}% of 0.8B) sha256={h}")
