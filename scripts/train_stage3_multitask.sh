#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

require_var VISION_ENCODER_PATH
require_var STAGE3_DATA
require_var DATA_ROOT
STAGE2_CHECKPOINT="${STAGE2_CHECKPOINT:-${OUTPUT_ROOT}/stage2_stip}"

run_distributed \
    --model_type satmind \
    --model_path "${STAGE2_CHECKPOINT}" \
    --vision_encoder "${VISION_ENCODER_PATH}" \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --spatial_merge_size 2 \
    --mm_max_length 8192 \
    --use_token_compression True \
    --temporal_token_selection difference \
    --temporal_token_keep_ratio 0.1 \
    --region_num_prototypes 10 \
    --data_path "${STAGE3_DATA}" \
    --data_folder "${DATA_ROOT}" \
    --image_aspect_ratio qwen2vl \
    --max_frames 2 \
    --inject_track_coordinates True \
    --bf16 True \
    --bits 16 \
    --lora_enable True \
    --lora_r 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --llm_lr 5e-6 \
    --mm_projector_lr 5e-6 \
    --region_encoder_lr 5e-6 \
    --learning_rate 5e-6 \
    --output_dir "${OUTPUT_ROOT}/stage3_multitask" \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --save_strategy steps \
    --save_steps 200 \
    --save_total_limit 2 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --gradient_checkpointing_kwargs '{"use_reentrant": true}' \
    --ddp_find_unused_parameters False \
    --report_to none \
    --run_name satmind_stage3_multitask \
    --seed 42 \
    --no_use_batch_flattening

