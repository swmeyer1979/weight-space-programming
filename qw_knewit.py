"""How early does the correct answer show up in the thinking text? Text only, no model.
Counts a hit only when the gold number is absent from the question itself."""
import json, re, sys
import numpy as np
num = re.compile(r"(?<![\d.])-?\d[\d,]*\.?\d*")
def norm(s):
    s = s.replace(",", "").rstrip(".")
    try: return float(s)
    except ValueError: return None
for p in sys.argv[1:]:
    rows = json.load(open(p))["rows"]
    usable = stuck = stuck_knew = 0; first_frac = []; after = []
    for r in rows:
        g = float(r["gold"])
        if any(norm(m.group()) == g for m in num.finditer(r["question"])): continue
        usable += 1
        think = r["text"].split("</think>")[0]
        pos = next((m.start() for m in num.finditer(think) if norm(m.group()) == g), None)
        if r["hit_limit"]:
            stuck += 1
            if pos is not None:
                stuck_knew += 1; first_frac.append(pos / len(think)); after.append(r["n_tokens"] * (1 - pos / len(think)))
    print(f"{p.split('/')[-1]}: usable {usable}/{len(rows)} | stuck {stuck} | stuck but had written the right answer {stuck_knew} ({100*stuck_knew/max(stuck,1):.0f}%)"
          + (f" | right answer first appears {100*np.median(first_frac):.0f}% of the way in (median) | ~{np.median(after):.0f} tokens spent after it (median)" if first_frac else ""))
