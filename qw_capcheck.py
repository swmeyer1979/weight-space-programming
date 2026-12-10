import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qw, mlx.core as mx, numpy as np
model, tok = qw.load_model()
print([k for k in dir(model.language_model) if not k.startswith("_")][:40])
ids = qw.prompt_ids(tok, "What is 17 + 25?")
ref = model(mx.array(ids)[None])[0, -1].astype(mx.float32)
resid, acts, ll = qw.capture(model, ids, [len(ids) - 1])
print(resid.shape, acts.shape)
tm = model.language_model.model
h = tm.norm(mx.array(resid[-1])[None].astype(mx.bfloat16))
mine = (h @ tm.embed_tokens.weight.T)[0, 0].astype(mx.float32) if ll is None else ll[0, 0].astype(mx.float32)
print("max abs logit diff vs model():", float(mx.abs(mine - ref).max()), "ref top:", tok.decode([int(mx.argmax(ref))]), "mine top:", tok.decode([int(mx.argmax(mine))]))
