"""Plaintext twin of Cerium's Llama block: run Cerium's own packed reference model (model_packed.py: the same
row packing, exp_approx, Newton 1/sqrt, sign-based max and SiLU that the DSL program implements) in float64 on a
1-layer checkpoint, next to an exact float64 Llama block, and compare both with the decrypted test outputs that
Cerium's runner prints (first 256 slots of every TestOutput).

  python twin.py <ckpt_dir> <out_dir> [--runner-log runner.log] [--sample 0]

Writes <out_dir>/twin.json: per test output name, twin vs exact and decrypted vs twin (cosine, max relative
error over the printed 256 slots), plus the inputs of every Newton 1/sqrt (where Cerium's tuned range breaks).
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

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("out", type=Path)
ap.add_argument("--runner-log", type=Path)
ap.add_argument("--sample", type=int, default=0)
ap.add_argument("--models", required=True, help="benchmarks/llama/llama_models of the Cerium checkout (run.sh setup)")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, a.models)
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", str(10800 + os.getpid() % 500))
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
import models.llama3.model_packed as MP  # noqa: E402
from models.llama3.generation import Llama3  # noqa: E402
from prompts import get_prompt  # noqa: E402

# Record what each Newton 1/sqrt sees (Cerium's inverse_sqrt starts from 2 exp(-(x/2 + 0.2)) + 0.2 and diverges
# once x y0^2 > 3).
ISQRT_IN = []
_inv_sqrt_packed = MP.inv_sqrt_packed


def inv_sqrt_packed(x, prefix):
    y0 = MP.exp_approx(-1 * (x * 0.5 + 0.2)) * 2 + 0.2
    ISQRT_IN.append({"site": prefix, "x_min": x.min().item(), "x_max": x.max().item(),
                     "x_y0sq_max": (x * y0 * y0).max().item()})
    return _inv_sqrt_packed(x, prefix)


MP.inv_sqrt_packed = inv_sqrt_packed
cwd = a.out / "work"
(cwd / f"reference_outputs_{a.sample}").mkdir(parents=True, exist_ok=True)
ref_pkl = cwd / f"reference_outputs_{a.sample}/reference_outputs_layer0.pkl"
cached = ref_pkl.exists() and len(pickle.load(open(ref_pkl, "rb"))) > 0
if not cached:
    pickle.dump({}, open(ref_pkl, "wb"))
os.chdir(cwd)
gen = Llama3.build(ckpt_dir=a.ckpt, max_seq_len=1024, max_batch_size=1, world_size=1, device="cpu", packed_model=True)
tokens = gen.formatter.encode_content(get_prompt(a.sample)).tokens
n = len(tokens)
if not cached:     # stops after block 0 and writes the reference outputs (about 5 min on 8 cores)
    gen.model.forward(torch.tensor([tokens]), 0)
twin = pickle.load(open(f"reference_outputs_{a.sample}/reference_outputs_layer0.pkl", "rb"))

# exact float64 block (as cerium-e2e's check_output.py)
from models.llama3.model import apply_rotary_emb, precompute_freqs_cis  # noqa: E402
sd = {k: v.double() for k, v in gen.model.state_dict().items()}
L = "layers.0."
x = sd["tok_embeddings.weight"][tokens].unsqueeze(0)


def rms(v, w, eps=1e-5):
    return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps) * w


xn = rms(x, sd[L + "attention_norm.weight"])
q = (xn @ sd[L + "attention.wq.weight"].T).view(1, n, 32, 128)
k = (xn @ sd[L + "attention.wk.weight"].T).view(1, n, 8, 128)
v = (xn @ sd[L + "attention.wv.weight"].T).view(1, n, 8, 128)
fc = precompute_freqs_cis(128, 256, 500000.0, True)[:n]
q, k = apply_rotary_emb(q, k, freqs_cis=fc)
k, v = k.repeat_interleave(4, 2), v.repeat_interleave(4, 2)
s = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(128)
s = s + torch.triu(torch.full((n, n), float("-inf"), dtype=torch.float64), 1)
att = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, -1), v).reshape(1, n, 4096)
h1 = x + att @ sd[L + "attention.wo.weight"].T
xn2 = rms(h1, sd[L + "ffn_norm.weight"])
gate = xn2 @ sd[L + "feed_forward.w1.weight"].T
up = xn2 @ sd[L + "feed_forward.w3.weight"].T
out = h1 + (torch.nn.functional.silu(gate) * up) @ sd[L + "feed_forward.w2.weight"].T
pack = lambda t: MP.row_pack_nx4096(t.float()).double()  # noqa: E731
exact = {}
for name, t in (("rmsnorm_att_res", xn), ("H", h1), ("rmsnorm_ffn_res", xn2), ("out", out)):
    pk = MP.row_pack_nx4096(t)
    for i in range(16):
        exact[f"{name}{i}"] = pk[i].double().numpy()
stats = {"tokens": n,
         "exact": {"input_rms": x.pow(2).mean().sqrt().item(), "H_rms": h1.pow(2).mean().sqrt().item(),
                   "H_ms_per_token_max": h1.pow(2).mean(-1).max().item(),
                   "H_ms_per_token_min": h1.pow(2).mean(-1).min().item(),
                   "attn_update_rms": (h1 - x).pow(2).mean().sqrt().item(),
                   "score_absmax": s[torch.isfinite(s)].abs().max().item(),
                   "gate_min": gate.min().item(), "gate_max": gate.max().item(),
                   "out_absmax": out.abs().max().item()},
         "isqrt_inputs": ISQRT_IN}

dec = {}
if a.runner_log:
    pat = re.compile(r"^block0_(\w+?)\[(\d+)\] \((.+)\)\s*$")
    for line in a.runner_log.open():
        m = pat.match(line)
        if m:
            dec.setdefault(m.group(1), {})[int(m.group(2))] = complex(m.group(3))
    # Cerium keeps the odd ciphertext of each pair in the imaginary part (b35_2 bootstraps x0 + x1 as one
    # complex ciphertext), so a test output's value is its real or its imaginary part, whichever carries it.
    dec = {k: np.array([d[i] for i in sorted(d)]) for k, d in dec.items()}
    dec = {k: (z.real if np.abs(z.real).max() >= np.abs(z.imag).max() else z.imag) for k, z in dec.items()}


def cmp(u, w):
    u, w = np.asarray(u, dtype=float), np.asarray(w, dtype=float)
    cos = float(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-300))
    return {"cos": cos, "max_rel": float(np.abs(u - w).max() / (np.abs(w).max() + 1e-300)),
            "absmax_a": float(np.abs(u).max()), "absmax_b": float(np.abs(w).max())}


rows = {}
for name in sorted(set(twin) | set(dec)):
    if not re.match(r"^(H|out|rmsnorm_(att|ffn)_res|attention_\w+|ffn_\w+)\d+$", name):
        continue
    r = {}
    tw = np.real(np.asarray(twin[name], dtype=complex)) if name in twin else None
    if tw is not None and name in exact:
        r["twin_vs_exact"] = cmp(tw, exact[name])
    if tw is not None and name in dec:
        m = len(dec[name])
        r["decrypted_vs_twin"] = cmp(dec[name], tw[:m])
    if name in dec and name in exact:
        r["decrypted_vs_exact"] = cmp(dec[name], exact[name][:len(dec[name])])
    if r:
        rows[name] = r
stats["rows"] = rows
# Cerium's 1/sqrt in RMSNorm: x = mean square / 0.01 (layer 0), y0 = 2 exp(-(x/2 + 0.2)) + 0.2, then Newton
# y <- y (3 - x y^2) / 2, which diverges when x y0^2 > 3. Its blow-up overflows the next bootstrap, and a
# bootstrap reduces coefficients, which mix every slot: the whole ciphertext is lost, not just that token.
for norm in ("att", "ffn"):
    if f"rmsnorm_{norm}_w_mean" in twin:
        xs = np.real(np.asarray(twin[f"rmsnorm_{norm}_w_mean"], dtype=complex))[255::256][:n]
        y0 = 2 * (1 - (xs / 2 + 0.2) / 128) ** 128 + 0.2
        stats[f"isqrt_{norm}"] = {"x_min": float(xs.min()), "x_max": float(xs.max()),
                                  "x_y0sq_max": float((xs * y0 * y0).max()),
                                  "tokens_diverging": int((xs * y0 * y0 > 3).sum()), "tokens": n}
(a.out / "twin.json").write_text(json.dumps(stats, indent=1))
summary = {}
for name, r in rows.items():
    base = name.rstrip("0123456789")
    for key, c in r.items():
        s_ = summary.setdefault(base, {}).setdefault(key, [])
        s_.append(c["cos"])
print(json.dumps(stats["exact"], indent=1))
print(json.dumps({k: v for k, v in stats.items() if k.startswith("isqrt_") and k != "isqrt_inputs"}, indent=1))
for base, d in summary.items():
    print(f"{base:28s}", {k: f"min cos {min(v):+.3f} mean {np.mean(v):+.3f}" for k, v in d.items()})
