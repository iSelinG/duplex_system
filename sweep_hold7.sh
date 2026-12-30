#!/usr/bin/env bash
# 只使用独立的完整表达/犹豫停顿校准数据。透传已核验的原始推理参数。
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?完整模型}" "${HOLD_CAL:?接管校准集}" "${OUT:?新输出目录}"
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT"
# 撤销设置继承原评测命令（开启时传 --cancel-while-voiced），整轮保持不变。
exec "${PYTHON:-python}" -u -m soulx_swift.eval_easyturn --model "$MODEL" --data "$HOLD_CAL" \
  --output "$OUT/hold" "$@" --finalize-mode argmax --hold-scope posthoc --cancel-feedback none \
  --accept-intent-threshold 0.8 --barge-in-threshold 0.8 --confirmation-mode 1 \
  --bias 0 --event-time confirmed --window-ms -150 600 --hold-ms 0 80 160 240 320 400 480
