"""Layer-0 FFN gate inputs g = RMSNorm(h1) W1 of the real Llama-3.1-8B on WikiText-2 test (128-token windows from
BOS, exact attention): the range a sign-free SiLU on [-R, R] has to cover.
  python gate_range.py <wikitext.txt> <ckpt_dir> <llama_models_dir> <out.json> [windows]"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

text_p, ckpt, models, out = sys.argv[1:5]
windows = int(sys.argv[5]) if len(sys.argv) > 5 else 64
sys.path.insert(0, models)
from models.llama3.model import apply_rotary_emb, precompute_freqs_cis  # noqa: E402
from models.llama3.tokenizer import Tokenizer  # noqa: E402

tok = Tokenizer(Path(ckpt) / "tokenizer.model")
ids = tok.encode(open(text_p).read(), bos=False, eos=False)
W = {k: v.double() for k, v in torch.load(f"{ckpt}/consolidated.00.pth", map_location="cpu").items()
     if k.startswith("layers.0.") or k == "tok_embeddings.weight"}
L = "layers.0."
T = 128
fc = precompute_freqs_cis(128, 256, 500000.0, True)[:T]
mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), 1)


def rms(v, w):
    return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-5) * w


stride = (len(ids) - T) // windows
gmax, gmin, absg = [], [], []
for w in range(windows):
    seq = torch.tensor([tok.bos_id] + ids[w * stride: w * stride + T - 1])
    x = W["tok_embeddings.weight"][seq].unsqueeze(0)
    xn = rms(x, W[L + "attention_norm.weight"])
    q = (xn @ W[L + "attention.wq.weight"].T).view(1, T, 32, 128)
    k = (xn @ W[L + "attention.wk.weight"].T).view(1, T, 8, 128)
    v = (xn @ W[L + "attention.wv.weight"].T).view(1, T, 8, 128)
    q, k = apply_rotary_emb(q, k, freqs_cis=fc)
    k, v = k.repeat_interleave(4, 2), v.repeat_interleave(4, 2)
    s = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(128) + mask
    h1 = x + torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, -1), v).reshape(1, T, 4096) @ W[L + "attention.wo.weight"].T
    g = rms(h1, W[L + "ffn_norm.weight"]) @ W[L + "feed_forward.w1.weight"].T
    gmax.append(g.max().item()), gmin.append(g.min().item())
    absg.append(np.random.default_rng(w).choice(g.abs().flatten().numpy(), 200000))
a = np.concatenate(absg)
rep = {"tokens": windows * T, "min": min(gmin), "max": max(gmax), "max_abs": max(max(gmax), -min(gmin)),
       "quantiles_abs_sampled": {q: float(np.quantile(a, q)) for q in (0.99, 0.999, 0.9999)}}
json.dump(rep, open(out, "w"), indent=1)
print(rep)
