#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

require_var VISION_ENCODER_PATH
require_var STAGE2_DATA
require_var DATA_ROOT
STAGE1_CHECKPOINT="${STAGE1_CHECKPOINT:-${OUTPUT_ROOT}/stage1_region_alignment}"

run_distributed \
    --model_type satmind \
    --model_path "${STAGE1_CHECKPOINT}" \
    --vision_encoder "${VISION_ENCODER_PATH}" \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --spatial_merge_size 2 \
    --use_token_compression True \
    --data_path "${STAGE2_DATA}" \
    --data_folder "${DATA_ROOT}" \
    --image_aspect_ratio qwen2vl \
    --max_frames 2 \
    --bf16 True \
    --bits 16 \
    --region_encoder_lr 1e-4 \
    --learning_rate 1e-4 \
    --output_dir "${OUTPUT_ROOT}/stage2_stip" \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 2 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --model_max_length 4096 \
    --gradient_checkpointing True \
    --ddp_find_unused_parameters False \
    --report_to none \
    --run_name satmind_stage2_stip \
    --no_use_batch_flattening

