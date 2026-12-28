#!/usr/bin/env bash
# 单卡运行所有对照。默认先检查数据，训练时须显式指定已核对的事件索引。
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
MODE=${MODE:-audit}
: "${P0_ROOT:?两份 expert 目录的共同父目录}"
case "$MODE" in
  audit) exec "$PYTHON" -m intent_rl.train --root "$P0_ROOT" --audit ;;
  build) exec "$PYTHON" -m intent_rl.train --root "$P0_ROOT" --build "${INDEX:?指定新索引文件}" ;;
  train) ;;
  *) echo 'MODE 仅接受 audit/build/train' >&2; exit 2 ;;
esac
: "${MODEL:?已训练的四态 intent v2 checkpoint}"
: "${INDEX:?已验证的 BC BI 对话事件索引}"
OUT=${OUT:-outputs_intent/$(date +%Y%m%d-%H%M%S)}
# 每步四事件。十种增训共用同一批特征和初始权重。
read -r -a methods <<< "${METHODS:-S1 S2 R0 R1 R8 R2 R3 R4 R1short R3short}"
exec "$PYTHON" -u -m intent_rl.train --root "$P0_ROOT" --model "$MODEL" \
  --index "$INDEX" --out "$OUT" --methods "${methods[@]}" \
  --steps "${STEPS:-80}" --dev "${DEV_PER_CELL:-20}" --seed "${SEED:-42}" \
  --threshold "${THRESHOLD:-0.8}" --ratio "${GRAD_RATIO:-0.2}" --lr "${LR:-0.0001}"
