#!/usr/bin/env bash
# 每个进程运行一组，避免并行实验覆盖已有目录。
set -euo pipefail
cd "$(dirname "$0")"
: "${P0_ROOT:?expert父目录}" "${MODEL:?原始四态模型}" "${PRIOR:?第四阶段400事件清单}"
method=${METHOD:-S1}
depth=${DEPTH:-0}
epochs=${EPOCHS:-1}
extra=${EXTRA_PER_CELL:-0}
args=()
if [[ "$extra" != 0 ]]; then
  args+=(--index "${INDEX:?追加事件需要全量审计索引}")
fi
out=${OUT:-outputs_intent/phase6-${method}-d${depth}-e${epochs}-x${extra}-s${SEED:-42}-$(date +%Y%m%d-%H%M%S)}
exec "${PYTHON:-python}" -u -m intent_rl.phase6 --model "$MODEL" --root "$P0_ROOT" \
  --prior "$PRIOR" --out "$out" --method "$method" --depth "$depth" --epochs "$epochs" \
  --steps "${TRAIN_PER_CELL:-80}" --dev "${DEV_PER_CELL:-20}" --extra "$extra" \
  --interval "${EVAL_EVERY:-20}" --lr "${HEAD_LR:-0.0001}" --backbone_lr "${BACKBONE_LR:-0.000001}" \
  --threshold "${THRESHOLD:-0.8}" --seed "${SEED:-42}" "${args[@]}"
