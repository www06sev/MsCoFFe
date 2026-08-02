#!/usr/bin/env bash
# train.sh -- launch a training run of the DEIMv2 / RT-DETR detector with the
# MsCoFFe enhancement, using the configs shipped in configs/.
#
# Usage
#   bash tools/train.sh                                    # default
#   bash tools/train.sh --config <path> --name <run> --gpus 0,1 --resume <ckpt>
#
# The defaults reproduce the main-paper recipe (DEIMv2-HGNetv2-L + MsCoFFe on
# UAVDT refined labels, 150 epochs, single GPU, AMP on).  Every argument is
# optional and maps directly to the train.py CLI.

set -euo pipefail

CFG="${CFG:-configs/deimv2/deimv2_hgnetv2l_uavdt_mscoffe.yml}"
NAME="${NAME:-DEIMv2_HGNetv2L_MsCoFFe_UAVDT}"
GPUS="${GPUS:-0}"
RESUME="${RESUME:-}"          # pass a checkpoint path to resume
FINETUNE="${FINETUNE:-}"      # pass a checkpoint path to warm-start the decoder
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-}"          # leave empty to keep what the yaml declares
EXTRA="${EXTRA:-}"            # extra -u key=value pairs, space separated

# ---------------------------------------------------------------------------
cd "$(dirname "$0")/.."
mkdir -p outputs

CMD=(python)
if [[ "${GPUS}" == *","* ]]; then
    # multi-GPU: use torchrun
    NPROC=$(echo "${GPUS}" | tr ',' '\n' | wc -l)
    CMD=(torchrun --nproc_per_node="${NPROC}" --master_port="${MASTER_PORT:-29500}")
fi
CMD+=(train.py -c "${CFG}")

[[ -n "${RESUME}" ]]  && CMD+=(-r "${RESUME}")
[[ -n "${FINETUNE}" ]] && CMD+=(-t "${FINETUNE}")
[[ -n "${EPOCHS}" ]]  && CMD+=(-u "epochs=${EPOCHS}")
CMD+=(-u "output_dir=outputs/${NAME}" "seed=${SEED}")

# extra overrides, tokenised on whitespace
if [[ -n "${EXTRA}" ]]; then
    for pair in ${EXTRA}; do CMD+=(-u "${pair}"); done
fi

export CUDA_VISIBLE_DEVICES="${GPUS}"
echo "[train.sh] ${CMD[*]}"
exec "${CMD[@]}"
