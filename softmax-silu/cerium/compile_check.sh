#!/bin/bash
# CPU-only check that a variant's hooks still build: Cerium constructs the variant's whole 1-block program
# (checking every level and scale) and compiles the function the variant changes to CUDA source. No GPU.
#   PYTHON=<python with Cerium's compiler> CERIUM=<patched Cerium checkout> compile_check.sh <variant>...
# CERIUM is $WORK/cerium after `run.sh setup`; PYTHONPATH must reach its built cerium.compiler.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${CERIUM:?patched Cerium checkout}" "${PYTHON:=python}"
out_root=${OUT:-$PWD/compile-check}
declare -A changed=([baseline]=silu [baseline_real]=silu [ffn10240]=silu [bilinear_glu]=silu
    [P1k8]=p1_public_av [A3d3]=softmax_128x128_vec [P3A2c12d7k256_real]=softmax_128x128_vec
    [P3A2c12d7k1024_real]=softmax_128x128_vec [P3A2c20g40repackK256dump_real]=softmax_128x128_vec
    [stack_P3A2c12d7k256_F3R16d20_real]=silu)
for name in "$@"; do
    out=$out_root/$name; rm -rf "$out"; mkdir -p "$out"
    (
        FFN_DIM=14336 TRACK=baseline HOOK= COST_VARIANTS=
        source "$here/variants/$name.env"
        export COST_VARIANTS LLAMA_FFN_DIM=$FFN_DIM
        hook=(); for h in ${HOOK//,/ }; do hook+=(--hook "$here/hooks/$h"); done
        cd "$out"; start=$SECONDS
        PYTHONPATH=${PYTHONPATH:-}:$CERIUM timeout 3600 "$PYTHON" "$here/compile_variant.py" --track "$TRACK" \
            "${hook[@]}" --output "$out/outputs" --function "${changed[$name]}" > log 2>&1 && status=ok || status=FAILED
        echo "$name ${changed[$name]} $status $((SECONDS - start)) s"
    ) || true
done
