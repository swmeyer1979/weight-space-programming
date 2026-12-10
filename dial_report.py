"""Summarize the doubt-dial sweep. Writes results/dial_summary.json and results/dial_chart.html."""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import qw  # noqa: E402

DOUBT = ("Wait", "But wait", "Is it", "Is there", "Is the", "What if", "Maybe", "Let's re", "Let's check",
         "Let's look", "Let's try", "Let's assume", "Let's double", "Could", "Does", "However", "Actually",
         "Hold on", "Or ", "Perhaps", "Hmm", "Alternatively", "Did ", "Am I", "Let me re", "Let me check")
LEAD = re.compile(r"^[\s\*\-\#\d\.\)\(_>]*")
NUM = re.compile(r"(?<![\d.])-?\d[\d,]*\.?\d*")


def as_float(s):
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def summarize(path):
    rows = json.load(open(path))["rows"]
    s = qw.score(rows, [{"gold": r["gold"]} for r in rows])
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    spiral = sum(r["hit_limit"] for r in rows)
    wrong = n - correct - spiral
    toks = sum(r["n_tokens"] for r in rows)
    doubt = 0
    knew = spiral_usable = 0
    for r in rows:
        think = r["text"].split("</think>")[0]
        doubt += sum(LEAD.sub("", l).startswith(DOUBT) for l in think.split("\n"))
        if r["hit_limit"]:
            g = float(r["gold"])
            if any(as_float(m.group()) == g for m in NUM.finditer(r["question"])):
                continue
            spiral_usable += 1
            knew += any(as_float(m.group()) == g for m in NUM.finditer(think))
    return {"n": n, "correct": correct, "confident_wrong": wrong, "spiral": spiral,
            "accuracy": s["accuracy"], "mean_tokens": round(toks / n), "doubt_lines_per_1k": round(1000 * doubt / toks, 2),
            "spiral_knew_answer": knew, "spiral_checked": spiral_usable}


def main():
    out = {}
    for p in glob.glob(os.path.join(ROOT, "results", "dial_g*.json")):
        g = int(re.search(r"dial_g(-?\d+)\.json", p).group(1))
        out[g] = summarize(p)
    gains = sorted(out, reverse=True)
    json.dump({str(g): out[g] for g in gains}, open(os.path.join(ROOT, "results", "dial_summary.json"), "w"), indent=2)
    print(f"{'gain':>5} {'correct':>8} {'conf.wrong':>10} {'spiral':>7} {'tokens':>7} {'doubt/1k':>9} {'spiral knew':>12}")
    for g in gains:
        r = out[g]
        print(f"{g:>5} {r['correct']:>8} {r['confident_wrong']:>10} {r['spiral']:>7} {r['mean_tokens']:>7} "
              f"{r['doubt_lines_per_1k']:>9} {r['spiral_knew_answer']:>5}/{r['spiral_checked']:<6}")
    html = open(os.path.join(ROOT, "demo", "chart_template.html")).read()
    html = html.replace("__DATA__", json.dumps([{"gain": g, **out[g]} for g in gains]))
    open(os.path.join(ROOT, "results", "dial_chart.html"), "w").write(html)
    print("wrote results/dial_chart.html")


if __name__ == "__main__":
    main()
