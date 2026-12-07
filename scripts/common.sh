#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${SATMIND_ENV:-${ROOT_DIR}/configs/paths.env}"
if [[ -f "${ENV_FILE}" ]]; then
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
fi

PYTHON="${PYTHON:-python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_PORT="${MASTER_PORT:-29500}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs}"

require_var() {
    local name="$1"
    if [[ -z "${!name:-}" ]]; then
        echo "Required variable is empty: ${name}" >&2
        exit 2
    fi
}

run_distributed() {
    "${PYTHON}" -m torch.distributed.run \
        --nproc_per_node "${NPROC_PER_NODE}" \
        --master_port "${MASTER_PORT}" \
        -m satmind.train "$@"
}

