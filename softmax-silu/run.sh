#!/bin/bash
# Section 5 pipeline on one Linux machine with Apptainer and an NVIDIA GPU (we used A100 SXM4 80GB).
# Everything is written under $WORK (default ./work; about 30 GB per prepared variant).
#   run.sh setup <meta_llama31_8b_dir>   Cerium checkout + patches, image, runtime, real 1-layer checkpoint, prompt inputs
#   run.sh prep <variant>                build the variant's 1-block program, nvcc, encoded weights (CPU)
#   run.sh run <variant>                 time one block on the GPU -> $WORK/variants/<variant>/result.json
#   run.sh check <variant> [silu|poly20|linear] [softmax|p3a2c20]
#                                        decrypted block output vs FP64 -> $WORK/variants/<variant>/check-*.json
# <variant> is cerium/variants/<variant>.env. `prep baseline` first: other variants list the inputs they add
# relative to it. The *_real variants use the real layer-0 weights and their constants from cerium/constants/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
E=$(mkdir -p "${WORK:-$here/work}" && cd "${WORK:-$here/work}" && pwd)
# The Cerium the runs used: public Cerium 6b48704, the team's build and single-function changes
# (cerium/team-base.patch) and ours (cerium/patches/).
CERIUM_URL=https://github.com/CMU-CAOS/Cerium
CERIUM_REV=6b487041f69bcd04fb2138b8be87635ddeb128d6
image=$E/cerium/cerium.sif
in_image() { apptainer exec --nv --bind "$E" --bind "$here" --env CERIUM_E2E="$E" "$image" "$@"; }

case "${1:?stage}" in
setup)
    meta=$(cd "${2:?Meta Llama 3.1 8B checkpoint dir (consolidated.00.pth, params.json, tokenizer.model)}" && pwd)
    if [ ! -d "$E/cerium" ]; then
        git clone "$CERIUM_URL" "$E/cerium"
        git -C "$E/cerium" checkout --detach "$CERIUM_REV"
        git -C "$E/cerium" submodule update --init --recursive
        git -C "$E/cerium" apply "$here/cerium/team-base.patch"
        for p in "$here"/cerium/patches/*.patch; do git -C "$E/cerium" apply "$p"; done
    fi
    [ -s "$image" ] || (cd "$E/cerium" && apptainer build --fakeroot cerium.sif cluster/cerium.def)
    [ -f "$E/cerium/build/runtime-ok" ] || { in_image bash "$here/cerium/stage.sh" runtime && touch "$E/cerium/build/runtime-ok"; }
    cp "$meta/tokenizer.model" "$E/tokenizer.model"
    mkdir -p "$E/constants"; cp "$here"/cerium/constants/*.json "$E/constants/"
    models=$E/cerium/benchmarks/llama/llama_models
    if [ ! -s "$E/ckpt-real/consolidated.00.pth" ]; then
        in_image python "$here/twin/make_ckpt.py" real "$meta" "$E/ckpt-real"
        cp "$meta/tokenizer.model" "$E/ckpt-real/"
    fi
    [ -s "$E/shared/llama_inputs/sample0_prompt.pkl" ] || in_image bash "$here/cerium/stage.sh" inputs
    [ -s "$E/shared-real/llama_inputs/sample0_prompt.pkl" ] || in_image bash "$here/cerium/stage.sh" inputs ckpt-real shared-real
    # FP64 reference of Cerium's own packed block (check --twin)
    if [ ! -s "$E/ckpt-real/twin_reference_outputs_layer0.pkl" ]; then
        in_image python "$here/twin/twin.py" "$E/ckpt-real" "$E/twin" --models "$models"
        cp "$E/twin/work/reference_outputs_0/reference_outputs_layer0.pkl" "$E/ckpt-real/twin_reference_outputs_layer0.pkl"
    fi
    ;;
prep)
    in_image bash "$here/cerium/stage.sh" prep "${2:?variant}"
    ;;
run)
    V=$E/variants/${2:?variant}; status=0
    in_image bash "$here/cerium/stage.sh" run "$2" || status=$?
    in_image python "$here/cerium/summarize.py" "$V"
    cp "$V/result.json" "$V/result-$(date +%Y%m%d-%H%M%S).json"
    exit $status
    ;;
check)
    name=${2:?variant}
    ckpt=$(. "$here/cerium/variants/$name.env"; echo "${CKPT:-shared/weights}")
    . "$here/cerium/variants/$name.env"   # exports such as REPACK_PLUS_K reach the FP64 reference
    twin=(); [ -f "$E/$ckpt/twin_reference_outputs_layer0.pkl" ] && twin=(--twin "$E/$ckpt/twin_reference_outputs_layer0.pkl")
    cd "$E/variants/$name"
    in_image python "$here/cerium/check_output.py" "$E/variants/$name" "$E/$ckpt" \
        "$E/cerium/benchmarks/llama/llama_models" --act "${3:-silu}" --attn "${4:-softmax}" "${twin[@]}" \
        --out "check-${3:-silu}${4:+-$4}.json"
    ;;
*) echo "unknown stage $1" >&2; exit 2 ;;
esac
