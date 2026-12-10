"""Render side-by-side replay footage from the frozen dial test logs.

Every on-screen token comes from results/dial_g*.json (stored token ids decoded
with the model's own tokenizer). Only markdown markers (** and $) are removed
for legibility. Output: demo/footage/coldopen_16x9.mp4 and short_9x16.mp4.

Usage: .venv/bin/python demo/render_replay.py [--pid 11]
"""
import argparse
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dial_report import DOUBT, LEAD  # noqa: E402

FONTS = Path.home() / "Library/Fonts"
BG, PANEL, LINE, INK, MUTE = "#101517", "#1c2428", "#344147", "#f5f1e6", "#8a9499"
CYAN, RED = "#69dbe5", "#E11D2E"
FPS = 30
RATE = 55          # tokens per second, both panels, phase A
FAST = 8           # speed multiple for the original after the edit finishes
HOLD = 1.5         # seconds held after the edit answers
TAIL = 2.5         # seconds held at the end


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


def load_run(gain, pid, tok):
    row = json.load(open(ROOT / f"results/dial_g{gain}.json"))["rows"][pid]
    ids = json.loads(row["ids"]) if isinstance(row["ids"], str) else row["ids"]
    full = tok.decode(ids)
    if full.strip()[:200] != row["text"].strip()[:200]:
        raise SystemExit(f"decode mismatch for gain {gain} pid {pid}")
    return {"ids": ids, "row": row, "cache": {}}


def text_at(run, k, tok):
    k = max(0, min(k, len(run["ids"])))
    if k not in run["cache"]:
        run["cache"][k] = tok.decode(run["ids"][:k])
    return run["cache"][k]


def clean(s):
    """Display cleanup only: markdown and LaTeX markers. Words and numbers untouched."""
    s = s.replace("<think>", "").replace("</think>", "").replace("**", "").replace("$", "")
    s = s.replace("\\times", "×").replace("\\div", "÷").replace("\\cdot", "·")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"(?m)^(\s*)\*(\s+)", r"\1•\2", s)   # bullet markers
    return re.sub(r"\*([^*\n]+)\*", r"\1", s)        # single-star emphasis


def wrapped_tail(text, width, nlines):
    """Return the last nlines display lines as (text, starts_doubt_line, is_doubt)."""
    out = []
    for raw in text[-6000:].split("\n"):
        doubt = LEAD.sub("", raw).startswith(DOUBT)  # same rule as dial_report.py
        src = clean(raw)
        if not src.strip():
            continue
        for i, piece in enumerate(textwrap.wrap(src.strip(), width) or [""]):
            out.append(("  " + piece, doubt and i == 0, doubt))
    return out[-nlines:]


def first_answer_token(run, tok, gold):
    pat = re.compile(rf"=\s*{re.escape(gold)}(?!\d)")
    lo, hi = 1, len(run["ids"])
    if not pat.search(text_at(run, hi, tok)):
        return None
    while lo < hi:  # binary search for the first prefix containing the answer
        mid = (lo + hi) // 2
        if pat.search(text_at(run, mid, tok)):
            hi = mid
        else:
            lo = mid + 1
    return lo


def schedule(n_orig, n_edit):
    """Token counts shown per frame for (original, edited)."""
    t_edit = n_edit / RATE
    t_fast = t_edit + HOLD
    left_at_fast = RATE * t_fast
    t_end = t_fast + max(0, n_orig - left_at_fast) / (RATE * FAST)
    frames = []
    for f in range(int((t_end + TAIL) * FPS) + 1):
        t = f / FPS
        e = min(n_edit, int(RATE * t))
        o = int(RATE * t) if t < t_fast else int(left_at_fast + RATE * FAST * (t - t_fast))
        frames.append((min(n_orig, o), e, t >= t_fast and o < n_orig))
    return frames


def draw_panel(d, box, title, sub, lines, count, total, status, status_color, tag, fonts):
    x0, y0, x1, y1 = box
    d.rounded_rectangle(box, radius=10, fill=PANEL, outline=LINE, width=2)
    d.text((x0 + 24, y0 + 18), title, font=fonts["h"], fill=INK)
    d.text((x0 + 24, y0 + 56), sub, font=fonts["s"], fill=MUTE)
    d.text((x1 - 24, y0 + 22), f"{count:,} tokens", font=fonts["s"], fill=INK, anchor="ra")
    if tag:
        d.text((x1 - 24, y0 + 56), tag, font=fonts["s"], fill=CYAN, anchor="ra")
    d.line((x0 + 2, y0 + 92, x1 - 2, y0 + 92), fill=LINE, width=2)
    y = y0 + 108
    for txt, marker, doubt in lines:
        if marker:  # brand cursor block marks the start of each doubt line
            d.rectangle((x0 + 24, y + 5, x0 + 34, y + 23), fill=RED)
        d.text((x0 + 24, y), txt, font=fonts["b"], fill=RED if doubt else INK)
        y += fonts["lh"]
    if status:
        d.rectangle((x0 + 2, y1 - 64, x1 - 2, y1 - 2), fill=BG)
        d.text((x0 + 24, y1 - 48), status, font=fonts["h"], fill=status_color)


def render(kind, pid, runs, gold, question, tok, out):
    W, H = (1920, 1080) if kind == "16x9" else (1080, 1920)
    fonts = {"h": font("JetBrainsMono-Bold.ttf", 30), "s": font("JetBrainsMono-Medium.ttf", 22),
             "b": font("JetBrainsMono-Regular.ttf", 21), "w": font("JetBrainsMono-ExtraBold.ttf", 34), "lh": 29}
    char_w = fonts["b"].getlength("M")
    top = 190 if kind == "16x9" else 250
    if kind == "16x9":
        boxes = [(40, top, 950, H - 70), (970, top, W - 40, H - 70)]
    else:
        mid = top + (H - top - 70) // 2
        boxes = [(40, top, W - 40, mid - 10), (40, mid + 10, W - 40, H - 70)]
    widths = [int((b[2] - b[0] - 48) / char_w) for b in boxes]
    nlines = [int((b[3] - b[1] - 108 - 70) / fonts["lh"]) for b in boxes]
    orig, edit = runs["1"], runs["-5"]
    knew = first_answer_token(orig, tok, gold)
    frames = schedule(len(orig["ids"]), len(edit["ids"]))
    qlines = textwrap.wrap(question, 112 if kind == "16x9" else 62)[:3]
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                             "yuv420p", "-crf", "18", "-preset", "medium", str(out)], stdin=subprocess.PIPE)
    for o, e, fast in frames:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((40, 30), "SAM ON AI", font=fonts["w"], fill=INK)
        wx = 40 + fonts["w"].getlength("SAM ON AI ")
        d.rectangle((wx, 34, wx + 18, 66), fill=RED)
        d.text((W - 40, 38), f"GSM8K test · problem {pid}", font=fonts["s"], fill=MUTE, anchor="ra")
        for i, q in enumerate(qlines):
            d.text((40, 92 + i * 30), q, font=fonts["s"], fill=INK)
        o_done = o >= len(orig["ids"])
        e_done = e >= len(edit["ids"])
        draw_panel(d, boxes[0], "ORIGINAL", "doubt ×1" + (f"   ·   {FAST}× speed" if fast else ""),
                   wrapped_tail(text_at(orig, o, tok), widths[0], nlines[0]), o, len(orig["ids"]),
                   "Hit 4,096 tokens. Never answered." if o_done else None, RED,
                   f"had {gold} on screen at token {knew:,}" if knew and o >= knew else None, fonts)
        draw_panel(d, boxes[1], "EDITED", "doubt ×-5   ·   0.016% of weights changed",
                   wrapped_tail(text_at(edit, e, tok), widths[1], nlines[1]), e, len(edit["ids"]),
                   f"Answer: {gold}. Done." if e_done else None, CYAN, None, fonts)
        d.text((40, H - 50), f"Replayed from the frozen test log · Qwen3.5-0.8B · {RATE} tokens/s",
               font=fonts["s"], fill=MUTE)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit(f"ffmpeg failed for {out}")
    return len(frames), knew


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, default=11)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(ROOT / "models/Qwen3.5-0.8B")
    runs = {g: load_run(g, args.pid, tok) for g in ("1", "-5")}
    row = runs["1"]["row"]
    out_dir = ROOT / "demo/footage"
    out_dir.mkdir(exist_ok=True)
    for kind, name in (("16x9", "coldopen_16x9.mp4"), ("9x16", "short_9x16.mp4")):
        n, knew = render(kind, args.pid, runs, row["gold"], row["question"], tok, out_dir / name)
        print(f"{name}: {n} frames, {n / FPS:.1f}s, original had answer at token {knew}")


if __name__ == "__main__":
    main()
