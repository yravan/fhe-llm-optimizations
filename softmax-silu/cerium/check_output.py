"""Decrypted block outputs vs an exact float64 Llama block, and vs the cost lane's plaintext twin of Cerium.
  python check_output.py <variant_dir> <ckpt_dir> <llama_models_dir> [--act silu|linear] [--twin ref.pkl]
                         [--out check.json]
Reads fhe_outputs/sample0_block0.pkl. Every family of 16 packed ciphertexts (H*, out*, ...) is compared:
- Cerium bootstraps ciphertext pairs as x0 + i x1, so odd members carry their values in the imaginary part;
  each ciphertext is read from whichever part carries it (as ../twin/twin.py does).
- exact: H* against the block after attention (x + attn), out* against the whole block. --act linear replaces
  SiLU(v) by v (bilinear GLU). Use the real-weight checkpoint: random weights put Cerium's 1/sqrt outside its
  basin.
- --act f3soft: SiLU(g) replaced by q(s(g)) of hooks/silu_f3soft_scaled.py (the stack's exact reference).
- --attn p3a2c20: the exact block uses softmax_1(20 tanh(s/20)) (the P3A2c20 variants' exact reference).
- twin: the twin's reference_outputs_layer0.pkl (same names, packed slots), when given.
Reports cosine and max |error| / max |reference| per family, over the live token rows.
"""
import argparse
import json
import math
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("variant_dir", type=Path)
p.add_argument("ckpt_dir", type=Path)
p.add_argument("llama_models_dir", type=Path)
p.add_argument("--act", choices=["silu", "linear", "f3soft", "poly20"], default="silu",
               help="f3soft: hooks/silu_f3soft_scaled.py's soft clamp + degree-8 polynomial (the stack's SiLU)")
p.add_argument("--attn", choices=["softmax", "p3a2c20"], default="softmax",
               help="p3a2c20: the exact P3A2c20 block (soft-cap 20 tanh(s/20), softmax_1, exact exp and 1/x)")
p.add_argument("--twin", type=Path)
p.add_argument("--out", default="check.json")
a = p.parse_args()
sys.path.insert(0, str(a.llama_models_dir))
from models.llama3.model import apply_rotary_emb, precompute_freqs_cis  # noqa: E402


def carried(z):
    z = np.asarray(z, dtype=complex)
    return z.real if np.abs(z.real).max() >= np.abs(z.imag).max() else z.imag


def unpack(rows, n):
    out = np.zeros((n, 4096))
    for j in range(16):
        for i in range(n):
            out[i, 256 * j:256 * (j + 1)] = rows[j][256 * i:256 * (i + 1)]
    return out


def cmp(u, w):
    u, w = np.asarray(u, float).ravel(), np.asarray(w, float).ravel()
    return {"cos": float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-300)),
            "max_rel": float(np.abs(u - w).max() / (np.abs(w).max() + 1e-300)),
            "absmax_decrypted": float(np.abs(u).max()), "absmax_reference": float(np.abs(w).max())}


prompt = pickle.load(open(a.variant_dir / "llama_models/llama_inputs/sample0_prompt.pkl", "rb"))
first = carried(prompt["rmsnorm_att_input0"])
n = max(i + 1 for i in range(128) if np.abs(first[256 * i:256 * (i + 1)]).sum() > 0)
x = unpack([carried(prompt[f"rmsnorm_att_input{j}"]) for j in range(16)], n)

enc = pickle.load(open(a.variant_dir / "fhe_outputs/sample0_block0.pkl", "rb"))
families = {}
for key in enc:
    m = re.match(r"^(.*?)(\d+)$", key)
    if m:
        families.setdefault(m.group(1), {})[int(m.group(2))] = carried(enc[key])
families = {f: [d[i] for i in range(16)] for f, d in families.items() if sorted(d) == list(range(16))}

sd = torch.load(a.ckpt_dir / "consolidated.00.pth", map_location="cpu")
W = {k: v.double() for k, v in sd.items() if k.startswith("layers.0.")}
L = "layers.0."


def rms(v, w, eps=1e-5):
    return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps) * w


xt = torch.tensor(x).unsqueeze(0)
xn = rms(xt, W[L + "attention_norm.weight"])
q = (xn @ W[L + "attention.wq.weight"].T).view(1, n, 32, 128)
k = (xn @ W[L + "attention.wk.weight"].T).view(1, n, 8, 128)
v = (xn @ W[L + "attention.wv.weight"].T).view(1, n, 8, 128)
q, k = apply_rotary_emb(q, k, freqs_cis=precompute_freqs_cis(128, 256, 500000.0, True)[:n])
k, v = k.repeat_interleave(4, 2), v.repeat_interleave(4, 2)
s = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(128)
causal = torch.tril(torch.ones((n, n), dtype=torch.bool))
if a.attn == "p3a2c20":     # softmax_1 of the soft-capped scores (p3a2_twin.py exact_p3a2)
    cap = float(os.environ.get("REPACK_CAP", 20))   # the variant's soft-cap c (c tanh(s / c))
    z = torch.where(causal, cap * torch.tanh(s / cap), torch.tensor(float("-inf"), dtype=torch.float64))
    m = torch.clamp(z.max(-1, keepdim=True).values, min=0.0)
    e = torch.exp(z - m)
    k_plus = float(os.environ.get("REPACK_PLUS_K", 1.0))   # softmax with +k (the variant's env; 1 = softmax_1)
    probs = e / (k_plus * torch.exp(-m) + e.sum(-1, keepdim=True))
else:
    probs = torch.softmax(s + torch.triu(torch.full((n, n), float("-inf"), dtype=torch.float64), 1), -1)
h1 = xt + torch.einsum("bhqk,bkhd->bqhd", probs, v).reshape(1, n, 4096) @ W[L + "attention.wo.weight"].T
xn2 = rms(h1, W[L + "ffn_norm.weight"])
gate = xn2 @ W[L + "feed_forward.w1.weight"].T
if a.act in ("f3soft", "poly20"):
    import importlib.util
    hook = {"f3soft": "silu_f3soft_scaled.py", "poly20": "silu_poly20_scaled.py"}[a.act]
    spec = importlib.util.spec_from_file_location(a.act, Path(__file__).resolve().parent / "hooks" / hook)
    f3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f3)
    act = torch.tensor(f3.act(gate.numpy()))
else:
    act = torch.nn.functional.silu(gate) if a.act == "silu" else gate
out = h1 + (act * (xn2 @ W[L + "feed_forward.w3.weight"].T)) @ W[L + "feed_forward.w2.weight"].T
exact = {"H": h1[0].numpy(), "out": out[0].numpy(), "rmsnorm_att_res": xn[0].numpy(), "rmsnorm_ffn_res": xn2[0].numpy()}

twin = pickle.load(open(a.twin, "rb")) if a.twin else {}
live = np.zeros(32768, bool)
for i in range(n):
    live[256 * i:256 * (i + 1)] = True
result = {"variant": a.variant_dir.name, "act": a.act, "attn": a.attn, "tokens": n, "ckpt": str(a.ckpt_dir), "families": {}}
for fam, rows in sorted(families.items()):
    r = {}
    if fam in exact:
        r["vs_exact"] = cmp(unpack(rows, n), exact[fam])
    r["vs_exact_after_attention"] = cmp(unpack(rows, n), exact["H"])    # which stage a family is, if unsure
    r["vs_exact_block_output"] = cmp(unpack(rows, n), exact["out"])
    if all(f"{fam}{i}" in twin for i in range(16)):
        r["vs_twin"] = cmp(np.concatenate([rows[i][live] for i in range(16)]),
                           np.concatenate([np.real(np.asarray(twin[f"{fam}{i}"], complex))[live] for i in range(16)]))
    result["families"][fam] = r or {"note": "no reference"}
(a.variant_dir / a.out).write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result, indent=1))
