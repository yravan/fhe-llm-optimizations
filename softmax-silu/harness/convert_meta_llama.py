"""Convert a Meta-format Llama 3.1 checkpoint (consolidated.00.pth + params.json) to a Hugging Face folder.

  python convert_meta_llama.py <meta_dir> <out_dir> <hf_tokenizer_dir>

The tokenizer files are copied from an HF Llama 3.x folder (Llama 3.1 and 3.2 share the 128k tokenizer).
q/k projections are permuted from Meta's interleaved rotary layout to HF's rotate_half layout.
"""
import json, os, shutil, sys
import torch
from transformers import LlamaConfig, LlamaForCausalLM

meta, out, tok_dir = sys.argv[1:4]
p = json.load(open(os.path.join(meta, "params.json")))
dim, n_layers, n_heads = p["dim"], p["n_layers"], p["n_heads"]
n_kv = p.get("n_kv_heads", n_heads)
head_dim = dim // n_heads
# Llama 3 FFN width: multiple_of rounding of ffn_dim_multiplier * 8/3 * dim
hidden = int(8 * dim / 3)
hidden = int(p.get("ffn_dim_multiplier", 1.0) * hidden)
hidden = p["multiple_of"] * ((hidden + p["multiple_of"] - 1) // p["multiple_of"])

cfg = LlamaConfig(
    vocab_size=p["vocab_size"], hidden_size=dim, intermediate_size=hidden, num_hidden_layers=n_layers,
    num_attention_heads=n_heads, num_key_value_heads=n_kv, rms_norm_eps=p["norm_eps"], rope_theta=p["rope_theta"],
    max_position_embeddings=131072, bos_token_id=128000, eos_token_id=128001, tie_word_embeddings=False,
    rope_scaling=dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                      original_max_position_embeddings=8192) if p.get("use_scaled_rope") else None,
    torch_dtype="bfloat16")

sd = torch.load(os.path.join(meta, "consolidated.00.pth"), map_location="cpu", mmap=True, weights_only=True)


def permute(w, heads, rows):   # Meta interleaved (x0, x1) pairs -> HF halves
    return w.view(heads, rows // heads // 2, 2, dim).transpose(1, 2).reshape(rows, dim)


new = {"model.embed_tokens.weight": sd["tok_embeddings.weight"], "model.norm.weight": sd["norm.weight"],
       "lm_head.weight": sd["output.weight"]}
for l in range(n_layers):
    a, h = f"layers.{l}.", f"model.layers.{l}."
    new[h + "self_attn.q_proj.weight"] = permute(sd[a + "attention.wq.weight"], n_heads, dim)
    new[h + "self_attn.k_proj.weight"] = permute(sd[a + "attention.wk.weight"], n_kv, n_kv * head_dim)
    new[h + "self_attn.v_proj.weight"] = sd[a + "attention.wv.weight"]
    new[h + "self_attn.o_proj.weight"] = sd[a + "attention.wo.weight"]
    new[h + "mlp.gate_proj.weight"] = sd[a + "feed_forward.w1.weight"]
    new[h + "mlp.down_proj.weight"] = sd[a + "feed_forward.w2.weight"]
    new[h + "mlp.up_proj.weight"] = sd[a + "feed_forward.w3.weight"]
    new[h + "input_layernorm.weight"] = sd[a + "attention_norm.weight"]
    new[h + "post_attention_layernorm.weight"] = sd[a + "ffn_norm.weight"]

with torch.device("meta"):
    model = LlamaForCausalLM(cfg)
model.load_state_dict({k: v.to(torch.bfloat16) for k, v in new.items()}, assign=True, strict=True)
model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
    if os.path.exists(os.path.join(tok_dir, f)):
        shutil.copy(os.path.join(tok_dir, f), out)
print("saved", out, "intermediate_size", hidden)
