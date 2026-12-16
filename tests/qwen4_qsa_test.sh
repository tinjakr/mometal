#!/bin/sh
# CTest wrapper for the single-layer Qwen4 QSA check (test_qwen4_qsa --model). Runs only when MOMETAL_QWEN4_QSA_REF
# names a directory of long-context mlx-lm float32 dumps (n<N>_L<L>_{x,sel,score,out} files, see tests/test_qwen4_qsa.mm);
# otherwise it prints a message and passes.
#   MOMETAL_QWEN4_QSA_REF    the dump directory
#   MOMETAL_QWEN4_MODEL      model directory (default: "model_dir" in $MOMETAL_QWEN4_QSA_REF/manifest.json)
#   MOMETAL_QWEN4_QSA_CASES  "N:L ..." pairs to run (default: "16384:3 16384:39")
set -eu
exe="$1"
if [ -z "${MOMETAL_QWEN4_QSA_REF:-}" ]; then
    echo "test_qwen4_qsa_layer: skipped (set MOMETAL_QWEN4_QSA_REF to a directory of long-context reference dumps)"
    exit 0
fi
ref="$MOMETAL_QWEN4_QSA_REF"
model="${MOMETAL_QWEN4_MODEL:-}"
if [ -z "$model" ]; then
    model=$(sed -n 's/^ *"model_dir": *"\(.*\)",* *$/\1/p' "$ref/manifest.json" | head -n 1)
fi
if [ ! -f "$model/config.json" ]; then
    echo "test_qwen4_qsa_layer: FAIL: model directory '$model' has no config.json (set MOMETAL_QWEN4_MODEL)"
    exit 1
fi
rc=0
for c in ${MOMETAL_QWEN4_QSA_CASES:-16384:3 16384:39}; do
    "$exe" --model "$model" --ref "$ref" --n "${c%%:*}" --layer "${c##*:}" || rc=1
done
exit $rc
