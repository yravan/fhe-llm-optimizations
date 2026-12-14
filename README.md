# FHE Optimizations for LLM Inference

We study the cost of processing encrypted prompts and generating tokens. This repository accompanies our MIT 6.5940 report.

| Experiment | What we measure | Directory |
| --- | --- | --- |
| Llama 3.1 8B | Prefill time, GPU memory and attention error | [§3 Profiling](llama/profiling/) · [§4 Attention](llama/) |
| Llama 3.1 8B, one block | Time, bootstrap count and output error with softmax and SiLU circuits that avoid encrypted comparisons | [§5 Softmax and SiLU](softmax-silu/) |
| GPT-2 | Effect of packing sparse bootstrap inputs on bootstrap count, prefill time and memory | [Bootstrap packing](bootstrap-packing/) |
| Speculative decoding | Tokens per round by block size, encrypted verification time and a non-interactive encrypted round | [Speculative decoding](speculative-decoding/) |

## Reproduce the Llama results (Sections 3 and 4)

From the repository root, run the following command with Python 3.9 or newer. It checks the [saved measurements](llama/results/) and rebuilds the tables in `llama/build/report/` without a GPU, model weights or network access.

```sh
./llama/run.sh check
```

For fresh encrypted runs, use Linux, an NVIDIA L40S, GPU-enabled Docker and [Llama 3.1 8B access](https://huggingface.co/meta-llama/Llama-3.1-8B). Set `HF_TOKEN` in your shell. The script builds Cerium, prepares the model and runs both sections. See the [Llama guide](llama/) for resource requirements, individual experiments and output paths.

```sh
./llama/reproduce.sh
```

At 1,024 tokens, all three first-block attention circuits passed the 1% error check on **three of six keys**. On those keys, median time fell from **403.37 s** for streaming to **196.55 s** with merging and repacking, then **180.11 s** with self scores and alternating merges. All three circuits failed globally on the other keys. The runner retains failures and returns status 2 after completing the experiments if any attention result misses the limit.

At 2,048 tokens, streaming reduced isolated attention memory by **33%**. Across all 32 blocks, both schedules peaked at **44.39 GiB** at 1,024 tokens. Large hidden-state errors prevent an end-to-end speedup claim.

## Check the softmax and SiLU results (Section 5)

```sh
python3 softmax-silu/scripts/check_results.py
```

In one Llama block on an A100, a soft-cap, a denominator floor and one reciprocal shared across heads cut bootstrap calls from **184** to **86** and time by **21.8%**, or **27.4%** with a degree-20 SiLU. See the [softmax and SiLU guide](softmax-silu/) to rerun a variant.

## Authors

Yajvan Ravan, Isaac Kiniti, Alex Wu and Nour Massri

The Llama experiments use [Cerium](llama/runtime/NOTICE.md). See the [Apache 2.0 license](LICENSE.txt). The GPT-2 packing and speculative-decoding experiments patch [Perseus](speculative-decoding/NOTICE.md). Those patches are covered by Perseus's Business Source License 1.1, not by Apache 2.0.
