"""Shared helpers for the Qwen3.5-0.8B weight-edit experiment (MLX)."""
import json
import os
import re
import time

import mlx.core as mx
import numpy as np
import pandas as pd
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_presence_penalty, make_sampler

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, "models", "Qwen3.5-0.8B")
GSM = os.path.join(ROOT, "data", "gsm8k", "main")

# Post's Exp 8 sampling for thinking mode.
TEMP, TOP_P, TOP_K, PRESENCE = 0.6, 0.95, 20, 1.5


def load_model(edit=None):
    model, tok = load(MODEL_DIR)
    if edit:
        apply_edit(model, edit)
    return model, tok


def mlp_out(model, layer):
    """FFN output projection of a layer. Weight shape [hidden 1024, ffn 3584]."""
    return model.language_model.model.layers[layer].mlp.down_proj


def apply_edit(model, path):
    """Edit file: for each layer L, columns idx_L, unit direction dir_L, scale_L.

    W[:, j] <- W[:, j] - scale * (d . W[:, j]) * d     for j in idx
    scale 1.0 removes the direction from those columns.
    """
    z = np.load(path)
    for L in [int(x) for x in z["layers"]]:
        lin = mlp_out(model, L)
        W = np.array(lin.weight.astype(mx.float32))
        idx = z[f"idx_{L}"]
        d = z[f"dir_{L}"].astype(np.float32)
        d = d / np.linalg.norm(d)
        s = float(z[f"scale_{L}"])
        cols = W[:, idx]
        W[:, idx] = cols - s * np.outer(d, d @ cols)
        lin.weight = mx.array(W).astype(lin.weight.dtype)
    mx.eval(model.parameters())


def gsm8k(split):
    df = pd.read_parquet(os.path.join(GSM, f"{split}-00000-of-00001.parquet"))
    out = []
    for q, a in zip(df["question"], df["answer"]):
        gold = a.split("####")[-1].strip().replace(",", "")
        out.append({"question": q, "gold": gold})
    return out


def subset(items, n, seed):
    rng = np.random.RandomState(seed)
    return [items[i] for i in rng.permutation(len(items))[:n]]


def prompt_ids(tok, question, thinking=True):
    msgs = [{"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=thinking)


_num = re.compile(r"-?\d[\d,]*\.?\d*")


def split_thinking(text):
    """Returns (thinking, answer or None if thinking never closed)."""
    if "</think>" in text:
        t, a = text.split("</think>", 1)
        return t, a
    return text, None


def extract_answer(answer_text):
    """Final answer from the text after </think>.
    Order: last \\boxed{}; else last bold number on the last non-empty line;
    else last number on that line. Same rule for base and edited model.
    (First version took the last number anywhere and misread
    "**216** animals (36 koalas and 180 kangaroos)" as 180. Fixed on practice data.)
    """
    if answer_text is None:
        return None
    clean = lambda x: x.replace(",", "").rstrip(".")
    m = re.findall(r"\\boxed\{([^}]*)\}", answer_text)
    if m:
        nums = _num.findall(m[-1].replace("$", ""))
        if nums:
            return clean(nums[-1])
    lines = [l for l in answer_text.strip().split("\n") if l.strip()]
    if not lines:
        return None
    last = lines[-1].replace("$", "")
    bold = [n for seg in re.findall(r"\*\*([^*]+)\*\*", last) for n in _num.findall(seg)]
    if bold:
        return clean(bold[-1])
    nums = _num.findall(last)
    return clean(nums[-1]) if nums else None


def correct(pred, gold):
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


def generate(model, tok, prompts, max_tokens, seed, thinking=True):
    """Batched sampling. Returns list of dicts: text, n_tokens, hit_limit."""
    mx.random.seed(seed)
    sampler = make_sampler(temp=TEMP, top_p=TOP_P, top_k=TOP_K)
    procs = [make_presence_penalty(PRESENCE, 10**6)]   # stateless, shared by the batch
    t0 = time.time()
    r = batch_generate(model, tok, prompts, max_tokens=max_tokens, sampler=sampler,
                       logits_processors=procs, return_token_ids=True)
    dt = time.time() - t0
    out = []
    for text, ids in zip(r.texts, r.token_ids):
        out.append({"text": text, "n_tokens": len(ids), "hit_limit": len(ids) >= max_tokens,
                    "ids": [int(i) for i in ids]})
    return out, {"seconds": round(dt, 1), "gen_tokens": sum(o["n_tokens"] for o in out),
                 "tps": round(sum(o["n_tokens"] for o in out) / dt, 1)}


def score(rows, items):
    for o, it in zip(rows, items):
        th, ans = split_thinking(o["text"])
        o["closed_thinking"] = ans is not None
        o["pred"] = extract_answer(ans)
        o["gold"] = it["gold"]
        o["correct"] = correct(o["pred"], it["gold"])
    n = len(rows)
    return {"n": n, "accuracy": sum(o["correct"] for o in rows) / n,
            "hit_limit_rate": sum(o["hit_limit"] for o in rows) / n,
            "closed_thinking_rate": sum(o["closed_thinking"] for o in rows) / n,
            "mean_tokens": sum(o["n_tokens"] for o in rows) / n}


def save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def capture(model, ids, positions):
    """Forward one sequence with no cache. Record, at the given token positions:
       resid[L] = residual stream after layer L        -> [24, P, 1024]
       acts[L]  = FFN hidden activation (input of the output projection) -> [24, P, 3584]
    """
    import mlx.nn as nn
    from mlx_lm.models.base import create_attention_mask
    tm = model.language_model.model
    x = mx.array(ids)[None]
    h = tm.embed_tokens(x)
    fa_mask = create_attention_mask(h, None)
    pos = mx.array(positions)
    resid, acts = [], []
    for layer in tm.layers:
        if layer.is_linear:
            r = layer.linear_attn(layer.input_layernorm(h), None, None)
        else:
            r = layer.self_attn(layer.input_layernorm(h), fa_mask, None)
        hm = h + r
        m_in = layer.post_attention_layernorm(hm)
        a = nn.silu(layer.mlp.gate_proj(m_in)) * layer.mlp.up_proj(m_in)
        h = hm + layer.mlp.down_proj(a)
        resid.append(h[0, pos].astype(mx.float32))
        acts.append(a[0, pos].astype(mx.float32))
        mx.eval(resid[-1], acts[-1], h)
    logits_last = model.language_model.lm_head(tm.norm(h[:, -1:])) if hasattr(model.language_model, "lm_head") else None
    return np.stack([np.array(r) for r in resid]), np.stack([np.array(a) for a in acts]), logits_last
