"""Teacher-forced check on practice transcripts: probability that a line opens with doubt.
usage: qw_tfcheck.py <rows.json> <n_samples> [edit.npz ...]   ('base' is always run first)"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, mlx.core as mx
import qw
from qw_analyze import line_positions
rows = json.load(open(sys.argv[1]))["rows"][: int(sys.argv[2])]
for edit in [None] + sys.argv[3:]:
    model, tok = qw.load_model(edit)
    tm = model.language_model.model; E = tm.embed_tokens.weight
    if edit is None:   # doubt opener tokens = the actual first tokens of doubt lines
        cnt = {}
        for r in rows:
            for p, dflag in line_positions(tok, r["ids"]):
                if dflag: cnt[r["ids"][p + 1]] = cnt.get(r["ids"][p + 1], 0) + 1
        dset = mx.array(sorted(cnt)); print("doubt opener tokens:", [tok.decode([t]) for t, _ in sorted(cnt.items(), key=lambda x: -x[1])[:12]])
        end_id = tok.convert_tokens_to_ids("</think>")
    accD, accN, endp, n = [], [], [], 0
    for r in rows:
        pids = qw.prompt_ids(tok, r["question"]); pos = line_positions(tok, r["ids"])
        resid, _, _ = qw.capture(model, pids + r["ids"], [len(pids) + p for p, _ in pos])
        lg = (tm.norm(mx.array(resid[-1]).astype(E.dtype)) @ E.T).astype(mx.float32)
        pr = mx.softmax(lg, axis=-1)
        pd = np.array(pr[:, dset].sum(-1)); pe = np.array(pr[:, end_id])
        lab = np.array([d for _, d in pos])
        accD += list(pd[lab]); accN += list(pd[~lab]); endp += list(pe)
    print(f"{edit or 'base'}: P(doubt opener) at doubt lines {np.mean(accD):.3f} | at other lines {np.mean(accN):.3f} | mean P(</think>) {np.mean(endp):.5f}")
