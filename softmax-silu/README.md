# Removing comparisons from softmax and SiLU

Code and measurements for Section 5 of the report. One block of Cerium's 128-token Llama 3.1-8B prefill program runs with softmax and SiLU circuits that avoid encrypted comparisons. Softmax uses a soft-cap, a denominator floor and one reciprocal shared across heads. SiLU uses a degree-20 polynomial.

| Variant | Block (s) | Bootstraps | Output cosine vs FP64 |
| --- | ---: | ---: | ---: |
| Cerium | 18.35 | 184 | 0.9991 |
| Soft-cap, floor, shared reciprocal | 14.34 (−21.8%) | 86 | 0.9986 |
| + degree-20 SiLU | 13.32 (−27.4%) | 114 | 0.9995 |

Every timed run used one A100 SXM4 80GB GPU. Cerium's time is the mean of two runs on the same node as the variants. Each variant ran once.

## Check the saved results

```sh
python3 softmax-silu/scripts/check_results.py
```

It asserts every Section 5 number in the paper against [`results/nonlinear.json`](results/nonlinear.json). That file lists, for each number, the run it came from (result file, node, GPU, clock verdict) and the decrypted-output check.

## What each variant changes

Variants are `cerium/variants/<name>.env`. Hooks in `cerium/hooks/` replace Cerium DSL functions before the program is built, and Cerium checks every level and scale while it builds.

| Paper | Variant | Hooks |
| --- | --- | --- |
| Cerium, Table 1 | `baseline_real` | none |
| Soft-cap $c=12$, floor $k=256$, shared reciprocal | `P3A2c12d7k256_real` | `softmax_repack_scaled.py` |
| Same with $k=1024$ | `P3A2c12d7k1024_real` | `softmax_repack_scaled.py` |
| + degree-20 SiLU | `stack_P3A2c12d7k256_F3R16d20_real` | `softmax_repack_scaled.py`, `silu_poly20_scaled.py` |
| $c=20$, $k=256$ (fails), bootstrap error dump | `P3A2c20g40repackK256dump_real` | `softmax_repack_scaled.py` |
| Bilinear GLU, Table 2 | `bilinear_glu` | `bilinear_glu.py` |
| FFN pruned to equal cost | `ffn10240` | none (`patches/ffn-dim.patch`) |
| Fixed heads (8 of 32) | `P1k8` | `p1_fixed_heads.py` (`patches/p1-runner.patch`) |
| Sigmoid attention | `A3d3` | `cost_lane.py` |

`*_real` variants use the real layer-0 weights and the constants in `cerium/constants/`, which set the value and scale of every input a hook adds. The other variants use random weights with the same shapes; timing does not depend on the values. `cerium/scale_solve.py` recomputes the constants from the FP64 reference of Cerium's packed block (header of that file).

## Reproduce a variant

`run.sh setup` clones [Cerium](NOTICE.md) at `6b48704`, the revision the Llama experiments use, and applies `cerium/team-base.patch` (our build setup and single-function compilation) and the two patches in `cerium/patches/`.


Use Linux, Apptainer and an NVIDIA A100 or H100. You need the Meta Llama 3.1 8B checkpoint (`consolidated.00.pth`, `params.json`, `tokenizer.model`). Everything goes under `softmax-silu/work/` (set `WORK` to change it); a prepared variant takes about 30 GB.

```sh
bash softmax-silu/run.sh setup /path/to/Meta-Llama-3.1-8B   # Cerium + patches, image, runtime, inputs
bash softmax-silu/run.sh prep baseline                       # reference program; prepare it first
bash softmax-silu/run.sh prep P3A2c12d7k256_real             # build, compile and encode (CPU, about 30 min)
bash softmax-silu/run.sh run P3A2c12d7k256_real              # time one block -> work/variants/<name>/result.json
bash softmax-silu/run.sh check P3A2c12d7k256_real            # decrypted output vs FP64 -> check-silu.json
```

For the degree-20 SiLU stack, run `check` with `poly20`. For the bilinear GLU, run it with `linear`. `ARCHS` in a variant file sets the nvcc target (80 for A100, 90 for H100).

Without a GPU, `cerium/compile_check.sh` builds each variant's program and compiles the function it changes:

```sh
CERIUM=softmax-silu/work/cerium PYTHON=<python with Cerium's compiler> bash softmax-silu/cerium/compile_check.sh P3A2c12d7k256_real
```

## Model quality

`harness/` measures WikiText-2 perplexity of Llama 3.2-1B with Cerium's circuits emulated in plaintext, after LoRA fine-tuning. `harness/run.py --help` lists the options. The soft-cap and floor result is the `P3A2c12k256_cp7sp24` arm with the degree-7 cap (`--cap-poly-deg 7`); the bilinear GLU is the `F0anneal` arm. The saved perplexities and their source files are under `quality` in `results/nonlinear.json`.

## Other files

- `cerium/check_output.py`: decrypted block outputs against an FP64 Llama block.
- `cerium/dump_diag.py`: bootstrap error from a variant that decrypts each reciprocal bootstrap's input and output.
- `cerium/score_range.py`, `cerium/gate_range.py`: layer-0 score and gate ranges on WikiText-2.
- `twin/`: the 1-layer checkpoint (`make_ckpt.py`) and the FP64 reference of Cerium's packed block (`twin.py`).
