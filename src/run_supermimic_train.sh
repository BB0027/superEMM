#!/usr/bin/env bash
set -euo pipefail
RUN_NAME="${1:?need run_name}"
MAX_ITERS="${2:?need max_iters}"
SAVE_INT="${3:?need save_interval}"
NUM_ENVS="${4:-4096}"
LOG_INT="${5:-100}"

export WANDB_MODE=disabled
export WARP_CACHE_PATH=/mnt2/ztx/emm_supermimic_mvp/.warp_cache
export TORCHINDUCTOR_CACHE_DIR=/mnt2/ztx/emm_supermimic_mvp/.inductor_cache
export TMPDIR=/mnt2/ztx/emm_supermimic_mvp/tmp
export PYTHONUNBUFFERED=1

cd /mnt2/ztx/emm_supermimic_mvp/runs
exec /mnt2/ztx/emm_supermimic_mvp/supermimic/.venv/bin/python \
  /mnt2/ztx/emm_supermimic_mvp/supermimic/src/supermimic/scripts/train.py \
  SuperMimic-GenCoord-G1 \
  --motion-file /mnt2/ztx/emm_supermimic_mvp/data/g1_emm_packed \
  --num-envs "$NUM_ENVS" \
  --runner.actor-obs proprio \
  --runner.history-length 10 \
  --runner.run-name "$RUN_NAME" \
  --runner.max-iterations "$MAX_ITERS" \
  --runner.save-interval "$SAVE_INT" \
  --runner.log-interval "$LOG_INT"
