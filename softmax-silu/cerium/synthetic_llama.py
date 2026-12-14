"""Write a random-weight Llama-3.1-8B checkpoint in Meta's native format (consolidated.00.pth + params.json).

The agent's Hugging Face token has no access to meta-llama/Llama-3.1-8B. CKKS ops are data-oblivious, so
HE timing does not depend on weight values; anything accuracy-related from this checkpoint is meaningless.
Tensor names and shapes are checked against Cerium's own TransformerParams (strict load) before writing.
Usage: python synthetic_llama.py <cerium>/benchmarks/llama/llama_models <out_dir> [n_layers] [ffn_dim_multiplier] [multiple_of]
The optional arguments are for the Q3 sweep: block 0's packed parameters only need layer 0, and Meta's
hidden-width rule (multiple_of * ceil(multiplier * 2/3 * 4 * dim / multiple_of)) maps 1.3 -> 14336,
1.1 -> 12288, 0.9 -> 10240, 0.6 -> 7168 (multiple_of 1024) and 0.3 -> 3584 (multiple_of 512).
"""
import json
import sys
from pathlib import Path

import torch

models_dir, out_dir = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
n_layers = int(sys.argv[3]) if len(sys.argv) > 3 else 32
ffn_dim_multiplier = float(sys.argv[4]) if len(sys.argv) > 4 else 1.3
multiple_of = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
sys.path.insert(0, str(models_dir))

# Meta's published params.json for Llama-3.1-8B.
params = {"dim": 4096, "ffn_dim_multiplier": ffn_dim_multiplier, "multiple_of": multiple_of, "n_heads": 32, "n_kv_heads": 8,
          "n_layers": n_layers, "norm_eps": 1e-05, "rope_theta": 500000.0, "use_scaled_rope": True, "vocab_size": 128256}
dim, kv_dim, vocab = 4096, 8 * 128, 128256
ffn = int(ffn_dim_multiplier * int(2 * 4 * dim / 3))
ffn = multiple_of * ((ffn + multiple_of - 1) // multiple_of)

shapes = {"tok_embeddings.weight": (vocab, dim), "norm.weight": (dim,), "output.weight": (vocab, dim)}
for i in range(params["n_layers"]):
    p = f"layers.{i}."
    shapes.update({p + "attention.wq.weight": (dim, dim), p + "attention.wk.weight": (kv_dim, dim),
                   p + "attention.wv.weight": (kv_dim, dim), p + "attention.wo.weight": (dim, dim),
                   p + "feed_forward.w1.weight": (ffn, dim), p + "feed_forward.w2.weight": (dim, ffn),
                   p + "feed_forward.w3.weight": (ffn, dim),
                   p + "attention_norm.weight": (dim,), p + "ffn_norm.weight": (dim,)})

# Check against the module Cerium loads with strict=True.
import torch.distributed as dist
from fairscale.nn.model_parallel.initialize import initialize_model_parallel
from models.llama3.args import ModelArgs
from models.llama3.model_params import TransformerParams
import os
os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "10799")
dist.init_process_group("gloo", rank=0, world_size=1)
initialize_model_parallel(1)
with torch.device("meta"):
    reference = TransformerParams(ModelArgs(max_seq_len=1024, max_batch_size=1, **params)).state_dict()
expected = {k: tuple(v.shape) for k, v in reference.items()}
assert expected == shapes, (set(expected) ^ set(shapes), [k for k in shapes if k in expected and expected[k] != shapes[k]])

generator = torch.Generator().manual_seed(0)
state = {}
for name, shape in shapes.items():
    if name.endswith("norm.weight"):
        state[name] = torch.ones(shape, dtype=torch.bfloat16)
    else:
        state[name] = (torch.randn(shape, generator=generator, dtype=torch.float32) * 0.02).to(torch.bfloat16)
out_dir.mkdir(parents=True, exist_ok=True)
torch.save(state, out_dir / "consolidated.00.pth")
(out_dir / "params.json").write_text(json.dumps(params))
print("wrote", out_dir, sum(t.numel() for t in state.values()) / 1e9, "B params")
