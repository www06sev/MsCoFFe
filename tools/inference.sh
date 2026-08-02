#!/usr/bin/env bash
# inference.sh -- run the trained detector on a single image, a folder of
# images, or a video file, and save the annotated output.
#
# Usage
#   bash tools/inference.sh --input path/to/image.jpg --resume <ckpt>
#   bash tools/inference.sh --input path/to/folder    --resume <ckpt> --limit 20
#   bash tools/inference.sh --input path/to/video.mp4 --resume <ckpt>
#
# The default threshold (0.35) is a sensible value for UAV detection; tune it
# with `--threshold` if you want more or fewer boxes.  `--class-names` takes a
# comma-separated list; without it the class names are read from the COCO
# annotation file declared in the config.

set -euo pipefail

CFG="${CFG:-configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml}"
RESUME="${RESUME:-}"
INPUT="${INPUT:-}"
OUTPUT="${OUTPUT:-outputs/inference}"
THRESHOLD="${THRESHOLD:-0.35}"
CLASS_NAMES="${CLASS_NAMES:-}"    # comma-separated; optional
LIMIT="${LIMIT:-}"
NO_EMA="${NO_EMA:-}"
GPUS="${GPUS:-0}"

if [[ -z "${RESUME}" ]]; then
    echo "error: RESUME must point at a checkpoint." >&2; exit 2
fi
if [[ -z "${INPUT}" ]]; then
    echo "error: INPUT must point at an image / folder / video." >&2; exit 2
fi

# ---------------------------------------------------------------------------
cd "$(dirname "$0")/.."

CMD=(python inference.py -c "${CFG}" -r "${RESUME}"
     --input "${INPUT}" -o "${OUTPUT}"
     --threshold "${THRESHOLD}")

[[ -n "${CLASS_NAMES}" ]] && CMD+=(--class-names "${CLASS_NAMES}")
[[ -n "${LIMIT}" ]]       && CMD+=(--limit "${LIMIT}")
[[ "${NO_EMA:-0}" = "1" ]] && CMD+=(--no-ema)

export CUDA_VISIBLE_DEVICES="${GPUS}"
echo "[inference.sh] ${CMD[*]}"
exec "${CMD[@]}"
