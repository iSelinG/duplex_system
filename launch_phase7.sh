#!/usr/bin/env bash
# 训练和校准都复用第四阶段清单，独立输出目录防止覆盖旧实验。
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL:?四态原模型}" "${P0_ROOT:?两个专家包根目录}" "${PRIOR:?第四阶段400条清单}" "${OUT:?新输出目录}"
exec "${PYTHON:-python}" -u -m intent_rl.phase7 --model "$MODEL" --root "$P0_ROOT" \
 --prior "$PRIOR" --out "$OUT" --seed "${SEED:-42}" "$@"
