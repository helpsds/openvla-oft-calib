#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/yyz/openvla-oft-calib-v2
BASE=/home/yyz/models/openvla-7b-oft-finetuned-libero-spatial

REPORT_ROOT=$PROJECT/reports/exp7_delay_search
LOG_ROOT=$PROJECT/experiments/logs/exp7_delay_search

mkdir -p "$REPORT_ROOT" "$LOG_ROOT"

for DELAY in 4 8 16 32; do
    REPORT_DIR="$REPORT_ROOT/delay${DELAY}"
    LOCAL_LOG_DIR="$LOG_ROOT/delay${DELAY}"

    rm -rf "$REPORT_DIR" "$LOCAL_LOG_DIR"
    mkdir -p "$REPORT_DIR" "$LOCAL_LOG_DIR"

    echo
    echo "========================================"
    echo "Official OFT"
    echo "Gripper delay: $DELAY"
    echo "Episodes: 10"
    echo "========================================"

    CUDA_VISIBLE_DEVICES=2 \
    TOKENIZERS_PARALLELISM=false \
    MUJOCO_GL=egl \
    HF_HOME=/home/yyz/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    python -u \
      "$PROJECT/experiments/robot/libero/run_libero_eval.py" \
        --pretrained_checkpoint "$BASE" \
        --component_checkpoint "$BASE" \
        --task_suite_name libero_spatial \
        --num_trials_per_task 1 \
        --center_crop True \
        --use_l1_regression True \
        --use_decoupled_action_head False \
        --use_residual_gripper_calibration False \
        --use_diffusion False \
        --num_images_in_input 2 \
        --use_proprio True \
        --num_open_loop_steps 8 \
        --gripper_delay_steps "$DELAY" \
        --lora_rank 32 \
        --use_wandb False \
        --seed 7 \
        --local_log_dir "$LOCAL_LOG_DIR" \
        --run_id_note "exp7-delay-search-${DELAY}" \
        > "$REPORT_DIR/console.log" 2>&1

    TOTAL=$(
        grep -c "Success:" \
        "$REPORT_DIR/console.log" || true
    )

    SUCCESS=$(
        grep -c "Success: True" \
        "$REPORT_DIR/console.log" || true
    )

    FAILURE=$(
        grep -c "Success: False" \
        "$REPORT_DIR/console.log" || true
    )

    echo "delay=$DELAY"
    echo "Completed: $TOTAL"
    echo "Successes: $SUCCESS"
    echo "Failures: $FAILURE"
done

echo
echo "Delay search finished."
