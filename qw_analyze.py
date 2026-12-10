"""Contrast activations at line starts: doubt openers vs other openers.

For every line in the thinking text, take the token position just before the
line's first word. At that position the model is choosing how the line opens.
Class D: the line opens with doubt. Class N: anything else.
Accumulates per-layer means of the residual stream and FFN activations.
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import qw

DOUBT = ("Wait", "But wait", "Is it", "Is there", "Is the", "What if", "Maybe", "Let's re", "Let's check",
         "Let's look", "Let's try", "Let's assume", "Let's double", "Could", "Does", "However", "Actually",
         "Hold on", "Or ", "Perhaps", "Hmm", "Alternatively", "Did ", "Am I", "Let me re", "Let me check")
lead = re.compile(r"^[\s\*\-\#\d\.\)\(_>]*")

def line_positions(tok, ids):
    """[(gen_index_of_predicting_token, is_doubt)] for lines in the thinking part."""
    pieces = [tok.decode([i]) for i in ids]
    starts = np.cumsum([0] + [len(p) for p in pieces])
    text = "".join(pieces)
    end = text.find("</think>")
    if end < 0: end = len(text)
    out, off = [], 0
    for line in text[:end].split("\n"):
        c = off + lead.match(line).end()          # char offset of the first content char
        content = text[c:off + len(line)]
        off += len(line) + 1
        if len(content) < 3 or not content[0].isalpha():
            continue
        k = int(np.searchsorted(starts, c, side="right") - 1)   # token holding that char
        if starts[k] > c or k < 1:
            continue
        if pieces[k].strip() == "" or not content.startswith(pieces[k].strip()[:3]):
            continue                              # first word must start inside token k
        out.append((k - 1, content.startswith(DOUBT)))
    return out

def main():
    src, out = sys.argv[1], sys.argv[2]
    rows = json.load(open(src))["rows"]
    model, tok = qw.load_model()
    S = {}  # (group, cls) -> [sum_resid, sum_acts, n]; group = sample parity, for a split-half check
    for si, r in enumerate(rows):
        pids = qw.prompt_ids(tok, r["question"])
        pos = line_positions(tok, r["ids"])
        if len(pos) < 4: continue
        resid, acts, _ = qw.capture(model, pids + r["ids"], [len(pids) + p for p, _ in pos])
        lab = np.array([d for _, d in pos])
        for cls in (0, 1):
            m = lab == bool(cls)
            if not m.any(): continue
            key = (si % 2, cls)
            if key not in S: S[key] = [np.zeros((24, 1024)), np.zeros((24, 3584)), 0]
            S[key][0] += resid[:, m].sum(1); S[key][1] += acts[:, m].sum(1); S[key][2] += int(m.sum())
        print(si, len(pos), int(lab.sum()), flush=True)
    np.savez(out, **{f"{k}_{g}_{c}": S[(g, c)][i] for (g, c) in S for i, k in enumerate(("resid", "acts", "n"))})

if __name__ == "__main__":
    main()
