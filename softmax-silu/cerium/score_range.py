"""Layer-0 attention score range of the real Llama-3.1-8B on WikiText-2 test, in Cerium's 128-token windows.
  python score_range.py <wikitext.txt> <ckpt_dir> <llama_models_dir> <out.json> [windows]
Layer 0's input is the token embedding, so the scores s = q.k / sqrt(128) (RoPE, causal) need only layer 0."""
import json
import math
import sys

import numpy as np
import torch

text_p, ckpt, models, out = sys.argv[1:5]
windows = int(sys.argv[5]) if len(sys.argv) > 5 else 64
sys.path.insert(0, models)
from models.llama3.model import apply_rotary_emb, precompute_freqs_cis  # noqa: E402
from models.llama3.tokenizer import Tokenizer  # noqa: E402

from pathlib import Path
tok = Tokenizer(Path(ckpt) / "tokenizer.model")
ids = tok.encode(open(text_p).read(), bos=False, eos=False)
W = {k: v.double() for k, v in torch.load(f"{ckpt}/consolidated.00.pth", map_location="cpu").items()
     if k.startswith("layers.0.attention") or k == "tok_embeddings.weight"}
L = "layers.0."
T = 128
fc = precompute_freqs_cis(128, 256, 500000.0, True)[:T]
causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
stride = (len(ids) - T) // windows
mins, maxs, absvals, rowsums = [], [], [], []
CAP_COEFFS = [float(c) for c in __import__("os").environ.get("CAP_COEFFS", "0").split(",")]
for w in range(windows):
    seq = torch.tensor([tok.bos_id] + ids[w * stride: w * stride + T - 1])
    x = W["tok_embeddings.weight"][seq].unsqueeze(0)
    xn = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * W[L + "attention_norm.weight"]
    q = (xn @ W[L + "attention.wq.weight"].T).view(1, T, 32, 128)
    k = (xn @ W[L + "attention.wk.weight"].T).view(1, T, 8, 128)
    q, k = apply_rotary_emb(q, k, freqs_cis=fc)
    k = k.repeat_interleave(4, 2)
    s = (torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(128))[0]
    v = s[:, causal]
    cap = sum(c_ * (s / 80) ** i for i, c_ in enumerate(CAP_COEFFS)) * 80
    e = torch.where(causal, (1 + (cap - 8) / 128) ** 128, torch.zeros(()))
    rowsums.append(e.sum(-1).flatten().numpy())
    mins.append(v.min().item()), maxs.append(v.max().item())
    absvals.append(v.abs().flatten().numpy())
a = np.concatenate(absvals)
rs = np.concatenate(rowsums)
rep = {"tokens": windows * T, "windows": windows, "min": min(mins), "max": max(maxs), "max_abs": float(a.max()),
       "quantiles_abs": {q: float(np.quantile(a, q)) for q in (0.99, 0.999, 0.9999, 0.99999)},
       "row_sum_max": float(rs.max()), "row_sum_min": float(rs.min()),
       "row_sum_quantiles": {q: float(np.quantile(rs, q)) for q in (0.001, 0.5, 0.999)},
       "per_window_max_abs": [max(-m, M) for m, M in zip(mins, maxs)]}
json.dump(rep, open(out, "w"), indent=1)
print({k: v for k, v in rep.items() if k != "per_window_max_abs"})
