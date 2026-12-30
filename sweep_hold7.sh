#!/usr/bin/env bash
# 只使用独立的完整表达/犹豫停顿校准数据。透传已核验的原始推理参数。
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?完整模型}" "${HOLD_CAL:?接管校准集}" "${OUT:?新输出目录}"
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
for cancel in off on; do
  flags=()
  if [[ "$cancel" == on ]]; then flags+=(--cancel-while-voiced); fi
  "${PYTHON:-python}" -u -m soulx_swift.eval_easyturn --model "$MODEL" --data "$HOLD_CAL" \
    --output "$OUT/$cancel" "$@" --hold-ms 0 80 160 240 320 400 480 \
    --window-ms -150 600 "${flags[@]}"
done
