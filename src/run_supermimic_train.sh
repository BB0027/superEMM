#!/usr/bin/env bash
set -euo pipefail
RUN_NAME="${1:?need run_name}"
MAX_ITERS="${2:?need max_iters}"
SAVE_INT="${3:?need save_interval}"
NUM_ENVS="${4:-4096}"
LOG_INT="${5:-100}"

export WANDB_MODE=disabled
SUPEREMM_ROOT="${SUPEREMM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SUPERMIMIC_ROOT="${SUPERMIMIC_ROOT:-${SUPEREMM_ROOT}/supermimic}"
PYTHON_BIN="${PYTHON_BIN:-${SUPERMIMIC_ROOT}/.venv/bin/python}"
PACKED_DIR="${PACKED_DIR:-${SUPEREMM_ROOT}/data/g1_emm_packed}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-${SUPEREMM_ROOT}/.warp_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${SUPEREMM_ROOT}/.inductor_cache}"
export TMPDIR="${TMPDIR:-${SUPEREMM_ROOT}/tmp}"
export PYTHONUNBUFFERED=1

mkdir -p "$WARP_CACHE_PATH" "$TORCHINDUCTOR_CACHE_DIR" "$TMPDIR" "${SUPEREMM_ROOT}/runs"
cd "${SUPEREMM_ROOT}/runs"
exec "$PYTHON_BIN" \
  "${SUPERMIMIC_ROOT}/src/supermimic/scripts/train.py" \
  SuperMimic-GenCoord-G1 \
  --motion-file "$PACKED_DIR" \
  --num-envs "$NUM_ENVS" \
  --runner.actor-obs proprio \
  --runner.history-length 10 \
  --runner.run-name "$RUN_NAME" \
  --runner.max-iterations "$MAX_ITERS" \
  --runner.save-interval "$SAVE_INT" \
  --runner.log-interval "$LOG_INT"
