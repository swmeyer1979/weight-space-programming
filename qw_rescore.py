import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qw
for p in sys.argv[1:]:
    d = json.load(open(p)); rows = d["rows"]
    s = qw.score(rows, [{"gold": r["gold"]} for r in rows])
    print(f"{os.path.basename(p):38s} acc {s['accuracy']:.3f} | hit_limit {s['hit_limit_rate']:.3f} | closed {s['closed_thinking_rate']:.3f} | mean_tokens {s['mean_tokens']:.0f} | n {s['n']}")
