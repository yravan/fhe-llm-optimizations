"""1-layer Llama-3.1-8B checkpoints for the twin and for cerium-e2e's output checks.

  python make_ckpt.py synthetic <out>            # cerium-e2e's: N(0, 0.02) everywhere, norms 1, seed 0 (same order)
  python make_ckpt.py real <real_ckpt_dir> <out> # layer 0 (+ embeddings, final norm, output) of the real model
  python make_ckpt.py scaled <real_ckpt_dir> <out>
      # realistic-scale synthetic: random N(0, s) with s = the real tensor's std, per tensor; for wq/wk/wv/w1/w3
      # per input channel (the column std, which carries the real model's outlier channels through the norm
      # gain), and norm gains copied from the real model's (they are 4096 public-looking numbers that set the
      # activation scale). Embeddings: N(0, real std). No real weight matrix is copied.
  python make_ckpt.py calibrated <real_ckpt_dir> <out> [gain=wq:5.6,wk:5.6,w1:8,w3:8,w2:4]
      # scaled, then per-matrix gains so that i.i.d. weights reach the real model's activation ranges at the
      # sites Cerium approximates (attention scores, SiLU gate, block output)
"""
import json
import sys
from pathlib import Path

import torch

kind = sys.argv[1]
gain = {}
if kind == "calibrated":
    spec = sys.argv[4] if len(sys.argv) > 4 else "wq:5.6,wk:5.6,w1:8,w3:8,w2:4"
    gain = {k: float(v) for k, v in (t.split(":") for t in spec.split(","))}
    out = Path(sys.argv[3])
else:
    out = Path(sys.argv[-1])
params = {"dim": 4096, "ffn_dim_multiplier": 1.3, "multiple_of": 1024, "n_heads": 32, "n_kv_heads": 8, "n_layers": 1,
          "norm_eps": 1e-05, "rope_theta": 500000.0, "use_scaled_rope": True, "vocab_size": 128256}
dim, kv, vocab, ffn = 4096, 1024, 128256, 14336
shapes = {"tok_embeddings.weight": (vocab, dim), "norm.weight": (dim,), "output.weight": (vocab, dim)}
p = "layers.0."
shapes.update({p + "attention.wq.weight": (dim, dim), p + "attention.wk.weight": (kv, dim),
               p + "attention.wv.weight": (kv, dim), p + "attention.wo.weight": (dim, dim),
               p + "feed_forward.w1.weight": (ffn, dim), p + "feed_forward.w2.weight": (dim, ffn),
               p + "feed_forward.w3.weight": (ffn, dim),
               p + "attention_norm.weight": (dim,), p + "ffn_norm.weight": (dim,)})
state, stats = {}, {}
if kind == "synthetic":
    g = torch.Generator().manual_seed(0)
    for name, shape in shapes.items():
        state[name] = (torch.ones(shape, dtype=torch.bfloat16) if name.endswith("norm.weight") else
                       (torch.randn(shape, generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16))
else:
    real = torch.load(Path(sys.argv[2]) / "consolidated.00.pth", map_location="cpu", mmap=True, weights_only=True)
    g = torch.Generator().manual_seed(0)
    for name, shape in shapes.items():
        r = real[name]
        assert tuple(r.shape) == shape, (name, r.shape)
        if kind == "real" or name.endswith("norm.weight"):
            state[name] = r.clone()
        else:
            rf = r.float()
            col = name.split(".")[-2] in ("wq", "wk", "wv", "w1", "w3")
            s = rf.std(dim=0, keepdim=True) if col else rf.std()
            state[name] = (torch.randn(shape, generator=g) * s * gain.get(name.split(".")[-2], 1.0)).to(torch.bfloat16)
        stats[name] = {"std": r.float().std().item(), "absmax": r.float().abs().max().item()}
out.mkdir(parents=True, exist_ok=True)
torch.save(state, out / "consolidated.00.pth")
(out / "params.json").write_text(json.dumps(params))
(out / "weight_stats.json").write_text(json.dumps(stats, indent=1))
print("wrote", out, kind)
