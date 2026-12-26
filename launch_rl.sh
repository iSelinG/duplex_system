#!/usr/bin/env bash
# 在原工程根目录启动五态 GRPO。环境变量覆盖默认值，末尾 CLI 参数优先级最高。
set -euo pipefail
cd "$(dirname "$0")"

# 与 launch_swift.sh 使用相同的集群变量。NPROC、ZERO2、OUT 兼容早期命令。
export NPROC_PER_NODE="${NPROC_PER_NODE:-${NPROC:-1}}"
export NNODES="${NNODES:-1}" NODE_RANK="${NODE_RANK:-0}" MASTER_PORT="${MASTER_PORT:-29500}"
export MODELSCOPE_OFFLINE="${MODELSCOPE_OFFLINE:-1}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" USE_HF="${USE_HF:-1}"
if (( NNODES > 1 )); then
  : "${MASTER_ADDR:?多机需设置主节点地址}"
fi
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
if (( NPROC_PER_NODE < 1 || NNODES < 1 || NODE_RANK < 0 || NODE_RANK >= NNODES )); then
  echo "进程数或节点编号无效" >&2; exit 2
fi
DEEPSPEED="${DEEPSPEED:-none}"
if [[ "${ZERO2:-0}" == 1 ]]; then DEEPSPEED=zero2; fi

# 数据与权重。B0 只读验证集，训练集和验证集都按文件名选取。
: "${MODEL:?请指定带有 soulx_layout 的五态 SFT 权重目录}"
DATA_DIR="${DATA_DIR:-/data/s00930307/vad_data_pipline/api_relabel/train_v3_api}"
TRAIN_DATA="${TRAIN_DATA:-$DATA_DIR/train.jsonl}"
VAL_DATA="${VAL_DATA:-$DATA_DIR/val.jsonl}"
EXP="${EXP:-J1}"
# PILOT 留空时完全沿用原实验。一个进程独占一张卡。
PILOT="${PILOT:-}"
if [[ -n "$PILOT" ]]; then
  case "$PILOT" in S0|S1|R1-V1|R2-V1|R1-V2|R2-V2|R-PAIR|R-FIRST|R-PROJ|R-WL) ;; *) echo "未知 PILOT"; exit 2;; esac
  [[ "$EXP" == J1 && "$DEEPSPEED" == none && "$NPROC_PER_NODE" == 1 && "$NNODES" == 1 ]] || {
    echo "PILOT 请保留默认 EXP，单卡且关闭 ZeRO"; exit 2; }
  ROUNDS="${ROUNDS:-40}"
  LEARNING_RATE="${LEARNING_RATE:-5e-7}"
  SAVE_STEPS="${SAVE_STEPS:-10}"
  EVAL_STEPS="${EVAL_STEPS:-10}"
  SCENE_COUNTS=0,0,4,0
  if [[ "$PILOT" == R-* ]]; then SCENE_COUNTS=0,0,2,2; fi
  UPDATE_EPOCHS=1
  KL_BETA=0
  SFT_ALPHA=1
  SEMANTIC_WEIGHT=0
  if [[ "$PILOT" == *-V2 ]]; then SEMANTIC_WEIGHT=0.5; fi
  TIME_WEIGHT=0
fi
OUTPUT_DIR="${OUTPUT_DIR:-${OUT:-outputs/rl/${PILOT:-$EXP}}}"
MANIFEST="${MANIFEST:-}"
VAL_MANIFEST="${VAL_MANIFEST:-$MANIFEST}"
options=()
# 配对实验可以单独调节事件损失，默认 0.01。
if [[ -n "${EVENT_WEIGHT:-}" ]]; then options+=(--event-weight "$EVENT_WEIGHT"); fi
if [[ -n "$PILOT" ]]; then options+=(--pilot "$PILOT" --ce-batch "${CE_BATCH:-128}" --ce-micro "${CE_MICRO:-8}" --rl-interval "${RL_INTERVAL:-4}"); fi
if [[ "$EXP" == B0 ]]; then
  TRAIN_DATA="$VAL_DATA"
  MANIFEST="$VAL_MANIFEST"
else
  options+=(--val "$VAL_DATA")
  if [[ -n "$VAL_MANIFEST" ]]; then options+=(--val-manifest "$VAL_MANIFEST"); fi
fi
if [[ -n "$MANIFEST" ]]; then options+=(--manifest "$MANIFEST"); fi
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then options+=(--resume "$RESUME_FROM_CHECKPOINT"); fi
if [[ "${REF_CPU:-0}" == 1 ]]; then options+=(--ref-cpu); fi
if [[ "${TRACE:-0}" == 1 ]]; then options+=(--trace); fi

# 每轮各抽多少个事件，顺序固定为 C、I、BC、BI。单场景实验沿用总数。
# 权重留空时由实验决定，避免 J0 被误设成完整奖励。
rounds=100
if [[ "$EXP" == S-* ]]; then rounds=20; fi
if [[ -n "${SEMANTIC_WEIGHT:-}" ]]; then options+=(--semantic-weight "$SEMANTIC_WEIGHT"); fi
if [[ -n "${TIME_WEIGHT:-}" ]]; then options+=(--time-weight "$TIME_WEIGHT"); fi
if [[ -n "${SFT_ALPHA:-}" ]]; then options+=(--sft-alpha "$SFT_ALPHA"); fi
args=(--model "$MODEL" --data "$TRAIN_DATA" --out "$OUTPUT_DIR" --experiment "$EXP"
  --attn-impl "${ATTN_IMPL:-sdpa}" --max-length "${MAX_LENGTH:-640}"
  --rounds "${ROUNDS:-$rounds}" --scene-counts "${SCENE_COUNTS:-3,3,3,1}"
  --group-size "${GROUP_SIZE:-4}" --update-epochs "${UPDATE_EPOCHS:-2}"
  --temperature "${TEMPERATURE:-1.0}" --kl-beta "${KL_BETA:-0.02}" --clip-epsilon "${CLIP_EPSILON:-0.2}"
  --lr "${LEARNING_RATE:-1e-6}" --weight-decay "${WEIGHT_DECAY:-0.01}"
  --warmup-ratio "${WARMUP_RATIO:-0.05}" --max-grad-norm "${MAX_GRAD_NORM:-1.0}"
  --eval-every "${EVAL_STEPS:-10}" --save-every "${SAVE_STEPS:-50}" --seed "${SEED:-42}"
  "${options[@]}" "$@")

# 每次反向处理一条轨迹，梯度累积次数由全局事件数、组大小和卡数推导。
world=$((NNODES * NPROC_PER_NODE))
launch=(python)
case "$DEEPSPEED" in
  none) mode=--multi_gpu ;;
  zero2) mode=--use_deepspeed ;;
  *) echo "DEEPSPEED 仅支持 none 或 zero2" >&2; exit 2 ;;
esac
if (( world > 1 )) || [[ "$DEEPSPEED" == zero2 ]]; then
  launch=(accelerate launch "$mode" --mixed_precision bf16 --num_processes "$world"
    --num_machines "$NNODES" --machine_rank "$NODE_RANK"
    --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT")
  if [[ "$DEEPSPEED" == zero2 ]]; then launch+=(--zero_stage 2); fi
fi
printf '启动命令 '; printf '%q ' "${launch[@]}" -m soulx_rl.train "${args[@]}"; printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then exit 0; fi
exec "${launch[@]}" -m soulx_rl.train "${args[@]}"
