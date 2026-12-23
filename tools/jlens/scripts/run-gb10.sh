#!/usr/bin/env bash
# Single-GPU J-Lens runner for DGX Spark (aarch64 + sm_121 GB10, 128 GB unified memory).
#
# Runs 1 shard of Inkling-2-Mini-Base (or Inkling-2-Mini) in BF16 (~37-40 GiB unified memory)
# with atomic checkpoints every 5 prompts, then merges and validates both `runs` (48 x [2304, 2304])
# and `layers` (24 x [2304, 2304]) canonical D10 .jlens.safetensors files.
#
# Usage:
#   DATA_DIR=/srv/nagaya/jlens ./tools/jlens/scripts/run-gb10.sh [--mode venv|docker] [--model-kind inkling2-base|inkling2]
#
# Reads tools/jlens/scripts/env.sh when present for INKLING2_BASE_WEIGHT_HASH, INKLING2_BASE_REVISION,
# PROMPTS_N, DIM_BATCH, MAX_SEQ_LEN, and optional GB10_PYTORCH_IMAGE.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ENV_FILE="${JLENS_ENV_FILE:-${SCRIPT_DIR}/env.sh}"

if [ -f "${ENV_FILE}" ]; then
    # shellcheck source=/dev/null
    source "${ENV_FILE}"
fi

MODE="venv"
MODEL_KIND="inkling2-base"
DRY_RUN=0

while [ $# -gt 0 ]; do
    case "$1" in
        --mode)
            MODE="${2:-}"
            shift 2
            ;;
        --model-kind)
            MODEL_KIND="${2:-}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        *)
            echo "usage: $0 [--mode venv|docker] [--model-kind inkling2-base|inkling2] [--dry-run]" >&2
            exit 2
            ;;
    esac
done

case "${MODEL_KIND}" in
    inkling2-base)
        WEIGHT_HASH="${INKLING2_BASE_WEIGHT_HASH:-blake3:0daa37f2d6e76ffaeea45e6a3fa3539c28b3305890fc305bce491e3d2fc04461}"
        REVISION="${INKLING2_BASE_REVISION:-b733a3f3232b24bf3f8015d80ca16705d972d40a}"
        OUT_STEM="inkling2-mini-base"
        ;;
    inkling2)
        WEIGHT_HASH="${INKLING2_WEIGHT_HASH:-blake3:dd559ba318dcd25ed1f11ccb2b74144cf91db7526047d9ed879bd132736b1b9a}"
        REVISION="${INKLING2_REVISION:-ed40e7da625f594fc9c4990f5f66be24873c22d7}"
        OUT_STEM="inkling2-mini"
        ;;
    *)
        echo "error: unsupported --model-kind '${MODEL_KIND}' (expected inkling2-base or inkling2)" >&2
        exit 2
        ;;
esac

if [ -z "${WEIGHT_HASH}" ]; then
    echo "error: weight hash is unset; copy env.sh.example to env.sh and fill in the weight_hash from GET /council/v2/identity" >&2
    exit 1
fi

DATA_DIR="${DATA_DIR:-${REPO_ROOT}/target/jlens}"
PROMPTS_N="${PROMPTS_N:-100}"
DIM_BATCH="${DIM_BATCH:-16}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-128}"
VENV_DIR="${VENV_DIR:-${DATA_DIR}/venv-gb10}"
GB10_PYTORCH_IMAGE="${GB10_PYTORCH_IMAGE:-nvcr.io/nvidia/pytorch:25.11-py3}"
CONTAINER_CLI="${CONTAINER_CLI:-docker}"
NVIDIA_SMI="${NVIDIA_SMI:-nvidia-smi}"

RUN_DIR="${DATA_DIR}/runs/${MODEL_KIND}"
OUT_DIR="${DATA_DIR}/out"

# Spec 3.1 GPU safety: refuse to start while another compute client holds the GPU.
# When nvidia-smi is available, gate on active compute apps so a running nagaya.service
# whose device 0 was released (POST /nagaya/v1/devices/0/release, spec 3.3b) can keep
# serving CPU engines and the object store. Otherwise fail closed on nagaya.service.
check_gpu_free() {
    if command -v "${NVIDIA_SMI}" >/dev/null 2>&1; then
        local apps
        if ! apps="$("${NVIDIA_SMI}" --query-compute-apps=pid,process_name --format=csv,noheader)"; then
            echo "error: ${NVIDIA_SMI} failed while checking GPU compute processes (spec 3.1)." >&2
            exit 1
        fi
        apps="$(printf '%s\n' "${apps}" | sed '/^[[:space:]]*$/d')"
        if [ -n "${apps}" ]; then
            echo "error: GPU compute processes are already running (spec 3.1):" >&2
            echo "${apps}" >&2
            echo "       Release device 0 (keeps CPU engines and object store online):" >&2
            echo "         curl -sS -X POST http://<http_bind>/nagaya/v1/devices/0/release" >&2
            echo "       (reclaim after: curl -sS -X POST http://<http_bind>/nagaya/v1/devices/0/reclaim)" >&2
            echo "       Or stop the unit: systemctl --user stop nagaya.service" >&2
            exit 1
        fi
        return 0
    fi
    if command -v systemctl >/dev/null 2>&1; then
        local svc_state
        svc_state="$(systemctl --user is-active nagaya.service 2>/dev/null || true)"
        if [ "${svc_state}" = "active" ]; then
            echo "error: nagaya.service is active and ${NVIDIA_SMI} is unavailable (spec 3.1: single compute client per GPU)." >&2
            echo "       Release device 0 first: curl -sS -X POST http://<http_bind>/nagaya/v1/devices/0/release" >&2
            echo "       Or stop it: systemctl --user stop nagaya.service" >&2
            exit 1
        fi
    fi
}

if [ "${DRY_RUN}" -eq 0 ]; then
    check_gpu_free
    mkdir -p "${DATA_DIR}/hf-cache" "${RUN_DIR}" "${OUT_DIR}"
fi

FIT_ARGS=(
    --model-kind "${MODEL_KIND}"
    --revision "${REVISION}"
    --weight-hash "${WEIGHT_HASH}"
    --n "${PROMPTS_N}"
    --shard-index 0
    --num-shards 1
    --dim-batch "${DIM_BATCH}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --checkpoint-every 5
)

case "${MODE}" in
    venv)
        if [ "${DRY_RUN}" -eq 1 ]; then
            echo "Mode: venv (${VENV_DIR})"
            echo "PYTHONPATH=${REPO_ROOT}/tools HF_HOME=${DATA_DIR}/hf-cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\"
            echo "  ${VENV_DIR}/bin/python3 -m jlens.fit ${FIT_ARGS[*]} --out-dir ${RUN_DIR}"
            echo "Merge & validate: ${OUT_DIR}/${OUT_STEM}.{runs,layers}.jlens.safetensors"
            exit 0
        fi
        if [ ! -x "${VENV_DIR}/bin/python3" ]; then
            echo "Creating GB10 venv at ${VENV_DIR} (inheriting system/NGC PyTorch via --system-site-packages)..."
            python3 -m venv --system-site-packages "${VENV_DIR}"
            "${VENV_DIR}/bin/pip" install --upgrade pip
            "${VENV_DIR}/bin/pip" install -r "${REPO_ROOT}/tools/jlens/requirements.txt" \
                "git+https://github.com/huggingface/transformers.git@046bdb8cc2"
        fi
        export PYTHONPATH="${REPO_ROOT}/tools"
        export HF_HOME="${DATA_DIR}/hf-cache"
        export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
        "${VENV_DIR}/bin/python3" -m jlens.fit "${FIT_ARGS[@]}" --out-dir "${RUN_DIR}"
        "${VENV_DIR}/bin/python3" -m jlens.merge \
            --shards-dir "${RUN_DIR}" --view runs \
            --out "${OUT_DIR}/${OUT_STEM}.runs.jlens.safetensors"
        "${VENV_DIR}/bin/python3" -m jlens.merge \
            --shards-dir "${RUN_DIR}" --view layers \
            --out "${OUT_DIR}/${OUT_STEM}.layers.jlens.safetensors"
        "${VENV_DIR}/bin/python3" -m jlens.validate \
            --lens "${OUT_DIR}/${OUT_STEM}.runs.jlens.safetensors" --weight-hash "${WEIGHT_HASH}"
        "${VENV_DIR}/bin/python3" -m jlens.validate \
            --lens "${OUT_DIR}/${OUT_STEM}.layers.jlens.safetensors" --weight-hash "${WEIGHT_HASH}"
        ;;
    docker)
        if [ "${DRY_RUN}" -eq 1 ]; then
            echo "Mode: docker (${GB10_PYTORCH_IMAGE})"
            echo "${CONTAINER_CLI} run --rm --gpus all -e PYTHONPATH=/workspace/tools -v ${REPO_ROOT}:/workspace:ro -v ${DATA_DIR}:/data ${GB10_PYTORCH_IMAGE} python3 -m jlens.fit ${FIT_ARGS[*]} --out-dir /data/runs/${MODEL_KIND}"
            echo "Merge & validate: ${OUT_DIR}/${OUT_STEM}.{runs,layers}.jlens.safetensors"
            exit 0
        fi
        HF_ENV=()
        if [ -n "${HF_TOKEN:-}" ]; then
            HF_ENV=(-e "HF_TOKEN=${HF_TOKEN}")
        fi
        "${CONTAINER_CLI}" run --rm --gpus all \
            "${HF_ENV[@]}" \
            -e HF_HOME=/data/hf-cache \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            -e PYTHONPATH=/workspace/tools \
            -v "${REPO_ROOT}:/workspace:ro" \
            -v "${DATA_DIR}:/data" \
            -w /workspace \
            "${GB10_PYTORCH_IMAGE}" \
            /bin/bash -c "
                export PYTHONPATH=/workspace/tools &&
                pip install --no-cache-dir -r tools/jlens/requirements.txt \
                    'git+https://github.com/huggingface/transformers.git@046bdb8cc2' &&
                python3 -m jlens.fit ${FIT_ARGS[*]} --out-dir /data/runs/${MODEL_KIND} &&
                python3 -m jlens.merge --shards-dir /data/runs/${MODEL_KIND} --view runs --out /data/out/${OUT_STEM}.runs.jlens.safetensors &&
                python3 -m jlens.merge --shards-dir /data/runs/${MODEL_KIND} --view layers --out /data/out/${OUT_STEM}.layers.jlens.safetensors &&
                python3 -m jlens.validate --lens /data/out/${OUT_STEM}.runs.jlens.safetensors --weight-hash '${WEIGHT_HASH}' &&
                python3 -m jlens.validate --lens /data/out/${OUT_STEM}.layers.jlens.safetensors --weight-hash '${WEIGHT_HASH}'
            "
        ;;
    *)
        echo "error: unknown --mode '${MODE}' (expected venv or docker)" >&2
        exit 2
        ;;
esac
