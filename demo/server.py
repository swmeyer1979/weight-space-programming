"""Doubt dial demo server. localhost only, standard library HTTP + server-sent events.

Two copies of Qwen3.5-0.8B, each with its own doubt gain. One token per side in
turn, so both panels stream at the same pace.

    .venv/bin/python -I demo/server.py [--port 8765]

Gain g scales the chosen columns' push along the doubt direction:
    W[:, j] <- W0[:, j] - (1 - g) * d (d . W0[:, j])
g = 1 is the original model. Same math as qw.apply_edit with scale s = 1 - g.
"""
import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_presence_penalty, make_sampler  # noqa: E402

import qw  # noqa: E402

EDIT = os.path.join(ROOT, "edits", "final_v1.npz")
GAIN_MIN, GAIN_MAX = -9.0, 3.0


class Dialed:
    """One model copy whose doubt gain can be set in place."""

    def __init__(self):
        self.model, self.tok = qw.load_model()
        z = np.load(EDIT)
        self.layers = [int(x) for x in z["layers"]]
        self.idx = {L: z[f"idx_{L}"] for L in self.layers}
        self.dir = {L: z[f"dir_{L}"].astype(np.float32) / np.linalg.norm(z[f"dir_{L}"]) for L in self.layers}
        self.w0 = {L: np.array(qw.mlp_out(self.model, L).weight.astype(mx.float32)) for L in self.layers}
        self.gain = 1.0

    def set_gain(self, g):
        g = float(min(GAIN_MAX, max(GAIN_MIN, g)))
        if g == self.gain:
            return
        s = 1.0 - g
        for L in self.layers:
            W = self.w0[L].copy()
            cols = W[:, self.idx[L]]
            d = self.dir[L]
            W[:, self.idx[L]] = cols - s * np.outer(d, d @ cols)
            lin = qw.mlp_out(self.model, L)
            lin.weight = mx.array(W).astype(lin.weight.dtype)
        mx.eval(self.model.parameters())
        self.gain = g


def load_problems():
    """The 100 held-out problems, tagged with how base and the frozen edit did."""
    items = qw.subset(qw.gsm8k("test"), 100, 0)
    tags = {}
    for name, path in (("base", "results/dial_g1.json"), ("edit", "results/dial_g-5.json")):
        p = os.path.join(ROOT, path)
        if os.path.exists(p):
            rows = json.load(open(p))["rows"]
            for i, r in enumerate(rows):
                out = "correct" if r["correct"] else ("spiral" if r["hit_limit"] else "wrong")
                tags.setdefault(i, {})[name] = out
    return [{"id": i, "question": it["question"], "gold": it["gold"], **tags.get(i, {})}
            for i, it in enumerate(items)]


class State:
    a = b = None
    problems = []
    lock = threading.Lock()
    run_id = 0


def stream_run(handler, pid, ga, gb, seed, cap):
    State.run_id += 1
    my_id = State.run_id
    with State.lock:                          # one generation at a time on the GPU
        if my_id != State.run_id:
            return
        prob = State.problems[pid]
        sides = {"a": State.a, "b": State.b}
        State.a.set_gain(ga)
        State.b.set_gain(gb)
        tok = State.a.tok
        prompt = mx.array(qw.prompt_ids(tok, prob["question"]))
        eos = set(tok.eos_token_ids)
        gens, detok, count, live = {}, {}, {}, {}
        for k, m in sides.items():
            mx.random.seed(seed)
            gens[k] = generate_step(prompt, m.model, max_tokens=cap,
                                    sampler=make_sampler(temp=qw.TEMP, top_p=qw.TOP_P, top_k=qw.TOP_K),
                                    logits_processors=[make_presence_penalty(qw.PRESENCE, 10**6)])
            detok[k] = tok.detokenizer
            count[k] = 0
            live[k] = True

        def send(obj):
            handler.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            handler.wfile.flush()

        send({"type": "start", "gold": prob["gold"], "ga": State.a.gain, "gb": State.b.gain, "cap": cap})
        try:
            while any(live.values()):
                if my_id != State.run_id:
                    send({"type": "cancelled"})
                    return
                for k in ("a", "b"):
                    if not live[k]:
                        continue
                    try:
                        t, _ = next(gens[k])
                    except StopIteration:
                        t = None
                    if t is None or t in eos:
                        detok[k].finalize()
                        live[k] = False
                        send({"type": "token", "side": k, "text": detok[k].last_segment, "n": count[k]})
                        send({"type": "done", "side": k, "reason": "cap" if t is None else "eos", "n": count[k]})
                        continue
                    count[k] += 1
                    detok[k].add_token(t)
                    seg = detok[k].last_segment
                    if seg:
                        send({"type": "token", "side": k, "text": seg, "n": count[k]})
            send({"type": "end"})
        except (BrokenPipeError, ConnectionResetError):
            return


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/", "/index.html"):
            body = open(os.path.join(HERE, "index.html"), "rb").read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == "/problems":
            self._json(State.problems)
        elif u.path == "/run":
            try:
                pid = int(q.get("pid", 0))
                ga, gb = float(q.get("ga", 1)), float(q.get("gb", -5))
                seed, cap = int(q.get("seed", 0)), min(int(q.get("cap", 4096)), 8192)
                if not 0 <= pid < len(State.problems):
                    raise ValueError("pid out of range")
            except ValueError as e:
                self.send_error(400, str(e))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            stream_run(self, pid, ga, gb, seed, cap)
        elif u.path == "/stop":
            State.run_id += 1
            self._json({"ok": True})
        else:
            self.send_error(404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print("loading two model copies...", flush=True)
    State.a, State.b = Dialed(), Dialed()
    State.problems = load_problems()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"ready on http://127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
