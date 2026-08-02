#!/usr/bin/env bash
# test.sh -- run COCO evaluation on a trained checkpoint.
#
# Usage
#   bash tools/test.sh
#   bash tools/test.sh --config <path> --resume <ckpt> --max-dets 500 --no-ema
#
# The defaults evaluate the MsCoFFe checkpoint against the validation split
# declared in the config.  `--max-dets 500` is recommended for UAVDT and
# VisDrone where a single frame routinely holds several hundred instances
# (COCO's default maxDets=[1, 10, 100] compresses the gap between methods).

set -euo pipefail

CFG="${CFG:-configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml}"
RESUME="${RESUME:-}"
MAX_DETS="${MAX_DETS:-}"
NO_EMA="${NO_EMA:-}"        # set to 1 to evaluate the raw weights
GPUS="${GPUS:-0}"
EXTRA="${EXTRA:-}"

if [[ -z "${RESUME}" ]]; then
    echo "error: RESUME must point at a checkpoint.  Either pass" \
         "--resume <ckpt> or export RESUME=<ckpt>." >&2
    exit 2
fi

# ---------------------------------------------------------------------------
cd "$(dirname "$0")/.."

CMD=(python evaluate.py -c "${CFG}" -r "${RESUME}")
[[ -n "${MAX_DETS}" ]] && CMD+=(--max-dets "${MAX_DETS}")
[[ "${NO_EMA:-0}" = "1" ]] && CMD+=(--no-ema)

if [[ -n "${EXTRA}" ]]; then
    for pair in ${EXTRA}; do CMD+=(-u "${pair}"); done
fi

export CUDA_VISIBLE_DEVICES="${GPUS}"
echo "[test.sh] ${CMD[*]}"
exec "${CMD[@]}"
