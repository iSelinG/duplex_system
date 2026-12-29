#!/usr/bin/env bash
# 原始 400 条清单必填。追加数据只有在 RUN_SECOND=1 时启用。
set -euo pipefail
cd "$(dirname "$0")"
: "${P0_ROOT:?两份expert包父目录}" "${MODEL:?四态v2基座}" "${PRIOR:?第四阶段events.jsonl}"
opts=()
case "${RUN_SECOND:-0}" in
  1) opts+=(--index "${INDEX:?核实后的全量候选索引}") ;;
  0) ;;
  *) echo 'RUN_SECOND 仅允许 0 或 1' >&2; exit 2 ;;
esac
if [[ -n "${METHODS:-}" ]]; then
    read -r -a methods <<< "$METHODS"
    opts+=(--methods "${methods[@]}")
fi
exec "${PYTHON:-python}" -u -m intent_rl.phase5 --root "$P0_ROOT" --model "$MODEL" \
  --prior "$PRIOR" --out "${OUT:-outputs_intent/phase5-$(date +%Y%m%d-%H%M%S)}" \
  --steps "${STEPS:-80}" --dev "${DEV_PER_CELL:-20}" --seed "${SEED:-42}" \
  --threshold "${THRESHOLD:-0.8}" --lr "${LR:-0.0001}" "${opts[@]}"
