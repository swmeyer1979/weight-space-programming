"""What is the text doing when generation hits the cap? Word-level stats, no model."""
import json, sys, re, collections
d = json.load(open(sys.argv[1])); rows = d["rows"]
print(d["summary"])
MARK = ["Wait", "However", "But", "Actually", "Hmm", "Let me re", "Let's re", "reconsider", "re-read", "Alternatively", "Hold on"]
for name, grp in (("HIT LIMIT", [r for r in rows if r["hit_limit"]]), ("FINISHED", [r for r in rows if not r["hit_limit"]])):
    if not grp: print(name, "none"); continue
    tot = sum(r["n_tokens"] for r in grp)
    c = {m: sum(r["text"].count(m) for r in grp) for m in MARK}
    print(f"\n{name}: n={len(grp)} mean_tokens={tot/len(grp):.0f} acc={sum(r['correct'] for r in grp)/len(grp):.2f}")
    print("  markers per 1000 tokens:", {m: round(1000*v/tot, 2) for m, v in c.items()})
    # first words of lines
    fw = collections.Counter()
    for r in grp:
        for line in r["text"].split("\n"):
            w = re.sub(r"^[\s\*\-\d\.\#]+", "", line).split(" ")[:2]
            if w and w[0]: fw[" ".join(w)] += 1
    print("  top line openers:", fw.most_common(14))
k = int(sys.argv[2]) if len(sys.argv) > 2 else 2
for r in [r for r in rows if r["hit_limit"]][:k]:
    t = r["text"]; print("\n=== HIT-LIMIT SAMPLE, gold", r["gold"], "| middle:\n", t[len(t)//2:len(t)//2+900], "\n--- tail:\n", t[-900:])
for r in [r for r in rows if not r["hit_limit"]][:1]:
    t = r["text"]; print("\n=== FINISHED SAMPLE, gold", r["gold"], "pred", r["pred"], "tokens", r["n_tokens"], "\n", t[-700:])
