#!/bin/sh
# CTest wrapper for the Qwen4-35B-A3B reference tests (test_qwen4_{hc,moe,ple,layers,ane}) and the whole-model checks
# (test_qwen4_model_{turns,pairs,abort,cache}).
#
# The tests compare single layers with mlx-lm reference activations and need the model weights, so they run only when
# MOMETAL_QWEN4_REF is set; otherwise this script prints a message and passes.
#   MOMETAL_QWEN4_REF    directory holding refdump_f32/ (float32 activations) and refdump/ (bf16 activations), each with
#                        manifest.json and p_chat/<key>.f32 raw files (written by mlx-lm on the same weights)
#   MOMETAL_QWEN4_MODEL  model directory (default: "model_dir" in $MOMETAL_QWEN4_REF/refdump_f32/manifest.json)
#   MOMETAL_QWEN4_MOE_ISO  optional directory of mlx-lm bf16 single-block MoE outputs for test_qwen4_moe's third column
#   MOMETAL_QWEN4_QSA_REF  optional: test_qwen4_model takes n4096_tokens.i32 and n8192_tokens.i32 from there
#   MOMETAL_QWEN4_DFLASH, MOMETAL_QWEN4_ANE  the DFlash 2 drafter and ANE pack directory of test_qwen4_model (default:
#                        auto-discovered sibling drafter and default pack cache directory)
# The single-layer tests load the weights of one or a few layers only; test_qwen4_model_* load the whole model.
#
# usage: qwen4_ref_test.sh NAME EXECUTABLE SOURCE_DIR
set -eu
name="$1"
exe="$2"
src="$3"

if [ -z "${MOMETAL_QWEN4_REF:-}" ]; then
    echo "$name: skipped (set MOMETAL_QWEN4_REF to a directory holding refdump_f32/ and refdump/ to run it)"
    exit 0
fi
ref="$MOMETAL_QWEN4_REF"
f32="$ref/refdump_f32"
bf16="$ref/refdump"
for d in "$f32" "$bf16"; do
    if [ ! -f "$d/manifest.json" ]; then
        echo "$name: FAIL: $d/manifest.json not found (MOMETAL_QWEN4_REF=$ref)"
        exit 1
    fi
done
model="${MOMETAL_QWEN4_MODEL:-}"
if [ -z "$model" ]; then
    model=$(sed -n 's/^ *"model_dir": *"\(.*\)",* *$/\1/p' "$f32/manifest.json" | head -n 1)
fi
if [ ! -f "$model/config.json" ]; then
    echo "$name: FAIL: model directory '$model' has no config.json (set MOMETAL_QWEN4_MODEL)"
    exit 1
fi

case "$name" in
    test_qwen4_hc|test_qwen4_layers)
        exec "$exe" "$model" "$f32" "$bf16"
        ;;
    test_qwen4_ane)
        exec "$exe" "$model" "$f32"
        ;;
    test_qwen4_moe)
        out="${TMPDIR:-/tmp}/mometal_test_qwen4_moe.$$"
        iso="${MOMETAL_QWEN4_MOE_ISO:-}"
        rc=0
        "$exe" --refdir "$f32" --model "$model" --iso "$iso" --time 0 --out "$out" || rc=$?
        rm -rf "$out"
        exit $rc
        ;;
    test_qwen4_model_*)
        exec "$exe" "${name#test_qwen4_model_}" "$model" "$f32" "${MOMETAL_QWEN4_QSA_REF:-}"
        ;;
    test_qwen4_ple)
        exec "$exe" --hash "$src/tests/data/qwen4_ple_hash.txt" --model "$model" --ref "$f32" --ref-bf16 "$bf16" \
            --no-net --no-timing
        ;;
    *)
        echo "qwen4_ref_test.sh: unknown test $name"
        exit 2
        ;;
esac
