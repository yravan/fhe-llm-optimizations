#!/bin/bash
# One stage of the Cerium Llama 1-block loop, run INSIDE cerium.sif (the team's cluster/cerium.def image).
#   stage.sh runtime            build Cerium's compiler + runtime for $RUNTIME_ARCHS (once per checkout)
#   stage.sh inputs [<ckpt> <dir>]  block-0 prompt inputs, shared by all variants (once); with a checkpoint
#                               (e.g. real weights) they go to $CERIUM_E2E/<dir>/llama_inputs instead of shared/
#   stage.sh prep <variant>     synthetic weights -> packed params -> DSL compile -> nvcc -> encoded weights (CPU only)
#   stage.sh run <variant>      time one block on the allocated GPU
# <variant> names variants/<variant>.env next to this script. Everything lands in $CERIUM_E2E/variants/<variant>/;
# each step appends "<step> <seconds>" to its stage-times.tsv. Layout of $CERIUM_E2E: see ../run.sh.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
E=${CERIUM_E2E:?set CERIUM_E2E to the scratch root}
root=$E/cerium
llama=$root/benchmarks/llama
export PATH=/opt/cerium-python/bin:$PATH
export PYTHONPATH=$root/build/cerium/python:$root
export LD_LIBRARY_PATH=$root/build/cerium/runtime:${LD_LIBRARY_PATH:-}
jobs=${SLURM_CPUS_PER_TASK:-8}
stage=${1:?stage}

timed() {  # timed <log path without .log> <cmd...>: run, log, append "<step> <wall seconds>" to $times
    local log=$1.log step; step=$(basename "$1"); shift
    local start=$SECONDS
    "$@" > "$log" 2>&1 || { echo "step $step failed, see $log" >&2; tail -20 "$log" >&2; exit 1; }
    echo "$step $((SECONDS - start))" >> "$times"
}

case "$stage" in
runtime)
    archs=${RUNTIME_ARCHS:-80;90}
    cd "$root"
    cmake -S . -B build -DPython3_EXECUTABLE=/opt/cerium-python/bin/python -DCMAKE_CUDA_ARCHITECTURES="$archs" -DCMAKE_BUILD_TYPE=Release
    cmake --build build --parallel "$jobs"
    python -c 'import cerium.compiler, cerium.runtime'
    ;;
inputs)
    S=$E/${3:-shared}; mkdir -p "$S"; cd "$S"; times=$S/stage-times.tsv
    ckpt=$S/weights; [ -n "${2:-}" ] && ckpt=$E/$2   # <ckpt> is relative to $CERIUM_E2E
    if [ -z "${2:-}" ]; then
        [ -s weights/consolidated.00.pth ] || timed synth python "$here/synthetic_llama.py" "$llama/llama_models" "$S/weights" 1
        cp "$E/tokenizer.model" weights/
    fi
    cd "$llama/llama_models"
    timed "$S/inputs" torchrun --standalone --nproc_per_node=1 -m completion_packed_inputs "$ckpt" \
        --world_size 1 --data_sample 0 --output_dir "$S/llama_inputs/"
    ls -la "$S/llama_inputs"
    ;;
prep|run)
    name=${2:?variant name}
    spec=$here/variants/$name.env
    V=$E/variants/$name
    times=$V/stage-times.tsv
    ;;&
prep)
    [ -f "$spec" ] || { echo "no $spec" >&2; exit 2; }
    FFN_DIM=14336 FFN_MULTIPLIER=1.3 FFN_MULTIPLE_OF=1024 TRACK=baseline HOOK= ARCHS=80 COST_VARIANTS=
    CKPT= INPUTS=shared   # CKPT: a 1-layer checkpoint dir under $CERIUM_E2E instead of synthetic weights
    CONSTANTS=            # constants/<variant>.json under $CERIUM_E2E (scale_solve.py): exact (value, scale) of added inputs
    source "$spec"
    export COST_VARIANTS   # read by hooks/cost_lane.py
    # Resumable (preemptible partitions requeue jobs): a step whose marker exists is skipped; a changed spec starts over.
    cmp -s "$spec" "$V/variant.env" 2>/dev/null || rm -rf "$V"
    mkdir -p "$V/llama_models/params"; cd "$V"
    rm -f prep-complete
    cp "$spec" variant.env
    ln -sfn "$E/$INPUTS/llama_inputs" llama_models/llama_inputs
    if [ ! -s llama_models/params/params_block0.pkl ]; then
        weights=$V/weights
        if [ -n "$CKPT" ]; then weights=$E/$CKPT; else
            timed synth python "$here/synthetic_llama.py" "$llama/llama_models" "$V/weights" 1 "$FFN_MULTIPLIER" "$FFN_MULTIPLE_OF"; fi
        (cd "$llama/llama_models" && DEVICE=cpu LLAMA_PARAMS_BLOCK=0 LLAMA_PARAMS_DIR="$V/llama_models/params" \
            timed "$V/pack" torchrun --standalone --nproc_per_node=1 -m run_params_direct "$weights" --world_size 1)
        rm -rf "$V/weights"
    fi
    if [ ! -f codegen-ok ]; then
        rm -rf outputs
        hook=(); for h in ${HOOK//,/ }; do hook+=(--hook "$here/hooks/$h"); done   # HOOK=a.py,b.py stacks hooks
        LLAMA_FFN_DIM=$FFN_DIM timed codegen python "$here/compile_variant.py" --track "$TRACK" "${hook[@]}" --output "$V/outputs"
        touch codegen-ok
    fi
    nvcc_all() {
        for cfg in outputs/*/compile_config; do
            fn=$(basename "$(dirname "$cfg")")
            [ -s "outputs/compiled/$fn/compile_config" ] && continue
            echo "== $fn"
            make -C "$llama" -j "$jobs" all FNAME="$fn" DIR="$V/outputs/$fn" CUDA_ARCHITECTURES="$ARCHS" \
                NVCC=/usr/local/cuda/bin/nvcc CXX=g++-12
            mkdir -p "outputs/compiled/$fn"
            cp -a "outputs/$fn/output/." "outputs/compiled/$fn/"
        done
    }
    [ -f nvcc-ok ] || { timed nvcc nvcc_all; touch nvcc-ok; }
    # Inputs this variant adds (new scalars/coefficients) get placeholder values: with_defaults.py.
    # The reference is the baseline variant's compiled program, so variants/baseline must stay prepared.
    python "$here/input_names.py" outputs/compiled "$E/variants/baseline/outputs/compiled" > extra_inputs.json
    fill=("$here/with_defaults.py" extra_inputs.json); [ -n "$CONSTANTS" ] && fill=("$here/with_constants.py" extra_inputs.json "$E/$CONSTANTS")
    [ -f remap-ok ] || { timed remap python "${fill[@]}" \
        "$llama/generate_remap_weights.py" --block_start 0 --num_blocks 1; touch remap-ok; }
    du -sh llama_plaintexts outputs > sizes.txt
    touch prep-complete
    ;;
run)
    [ -f "$V/prep-complete" ] || { echo "run prep $name first" >&2; exit 1; }
    cd "$V"
    ulimit -c 0          # a crashed runner left 37 GB core files and filled the scratch quota
    rm -rf llama_ciphertexts fhe_outputs
    python "$here/input_names.py" outputs/compiled "$E/variants/baseline/outputs/compiled" > extra_inputs.json
    nvidia-smi -L > gpus.txt
    nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 200 > device-memory.csv &
    sampler=$!
    trap 'kill $sampler 2>/dev/null || true' EXIT
    CONSTANTS=; source "$here/variants/$name.env"
    fill=("$here/with_defaults.py" extra_inputs.json); [ -n "$CONSTANTS" ] && fill=("$here/with_constants.py" extra_inputs.json "$E/$CONSTANTS")
    timed runner /usr/bin/time -v -o runner.time python "${fill[@]}" "$llama/llama_runner.py" \
        --data_sample 0 --block_start 0 --num_blocks 1 --gpus 1
    [ -s fhe_outputs/sample0_block0.pkl ]
    ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
