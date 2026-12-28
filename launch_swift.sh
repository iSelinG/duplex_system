#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

: "${TRAIN_DATA:?Set TRAIN_DATA to the converted training JSONL}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_PORT="${MASTER_PORT:-29500}"
if (( NNODES > 1 )); then
  : "${MASTER_ADDR:?Set MASTER_ADDR to rank 0 host for multi-node training}"
fi
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

export MODELSCOPE_OFFLINE="${MODELSCOPE_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export USE_HF="${USE_HF:-1}"
export SOULX_HISTORY_CONFIG="${SOULX_HISTORY_CONFIG:-}"
export BC_PREFIX_NONIDLE_PROB="${BC_PREFIX_NONIDLE_PROB:-}"
export BC_PREFIX_MAX_BLOCKS="${BC_PREFIX_MAX_BLOCKS:-}"
export BC_BOUNDARY_EXTEND="${BC_BOUNDARY_EXTEND:-}"
case "${WOASR_BACKEND:-glm}" in
  glm)
    MODEL="${MODEL:-pretrained_models/Qwen3-0.6B-woasr-native}"
    model_type=soulx_qwen3
    loss=soulx_state
    default_ds=zero2
    default_output=ckpt/swift_woasr
    ;;
  glm_intent)
    : "${MODEL:?Set MODEL to the output of python -m soulx_swift.prepare_intent}"
    export WOASR_BACKEND=glm_intent
    model_type=soulx_qwen3
    loss=soulx_state
    default_ds=zero2
    default_output=ckpt/swift_woasr_intent
    ;;
  duplex_pure_ce)
    : "${MODEL:?Set MODEL to the legacy full-vocabulary state_llm checkpoint}"
    model_type=soulx_duplex_lm
    loss=cross_entropy
    default_ds=zero2
    default_output=ckpt/duplex_pure_ce
    ;;
  *) echo "Unknown WOASR_BACKEND" >&2; exit 2 ;;
esac
options=()
if [[ -n "${VAL_DATA:-}" ]]; then
  options+=(--val_dataset "$VAL_DATA" --split_dataset_ratio 0)
elif [[ "${ALLOW_RANDOM_SPLIT:-0}" == "1" ]]; then
  options+=(--split_dataset_ratio "${VAL_RATIO:-0.02}")
else
  echo "Set VAL_DATA to a conversation/source-separated validation set. For a smoke test only, set ALLOW_RANDOM_SPLIT=1." >&2
  exit 2
fi
if [[ "${DEEPSPEED:-$default_ds}" != "none" ]]; then
  options+=(--deepspeed "${DEEPSPEED:-$default_ds}")
fi
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  options+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi

exec swift sft \
  --model "$MODEL" \
  --external_plugins "$PWD/soulx_swift/plugin.py" \
  --add_version false --model_type "$model_type" --template soulx_woasr \
  --task_type causal_lm --tuner_type full \
  --dataset "$TRAIN_DATA" \
  --loss_type "$loss" \
  --output_dir "${OUTPUT_DIR:-$default_output}" \
  --torch_dtype "${TORCH_DTYPE:-bfloat16}" \
  --attn_impl "${ATTN_IMPL:-sdpa}" \
  --max_length "${MAX_LENGTH:-2048}" \
  --max_steps "${MAX_STEPS:-1800}" \
  --learning_rate "${LEARNING_RATE:-2e-5}" \
  --warmup_ratio 0.05 --weight_decay 0.01 \
  --per_device_train_batch_size "${BATCH_SIZE:-1}" \
  --per_device_eval_batch_size "${EVAL_BATCH_SIZE:-1}" \
  --gradient_accumulation_steps "${GRAD_ACC:-8}" \
  --gradient_checkpointing true \
  --average_tokens_across_devices true \
  --ddp_find_unused_parameters false \
  --packing false --padding_free false --use_logits_to_keep false \
  --truncation_strategy right --strict true \
  --eval_strategy steps --eval_steps "${EVAL_STEPS:-200}" \
  --save_steps "${SAVE_STEPS:-200}" --save_total_limit 3 \
  --logging_steps 5 --report_to none \
  --dataloader_num_workers "${NUM_WORKERS:-4}" \
  --seed 42 \
  "${options[@]}" "$@"
