#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/yyz/openvla-oft-calib-v2
BASE=/home/yyz/models/openvla-7b-oft-finetuned-libero-spatial

REPORT_ROOT=$PROJECT/reports/exp7_delay_pilot
LOG_ROOT=$PROJECT/experiments/logs/exp7_delay_pilot

mkdir -p "$REPORT_ROOT" "$LOG_ROOT"

if ! grep -q "gripper_delay_steps" \
    "$PROJECT/experiments/robot/libero/run_libero_eval.py"; then
    echo "ERROR: run_libero_eval.py does not support gripper_delay_steps"
    exit 1
fi

for DELAY in 1 2 3; do
    REPORT_DIR="$REPORT_ROOT/delay${DELAY}"
    LOCAL_LOG_DIR="$LOG_ROOT/delay${DELAY}"

    # 清理同名旧预实验，避免统计到旧日志。
    rm -rf "$REPORT_DIR" "$LOCAL_LOG_DIR"
    mkdir -p "$REPORT_DIR" "$LOCAL_LOG_DIR"

    echo
    echo "========================================"
    echo "Official OFT"
    echo "Gripper delay: $DELAY"
    echo "Episodes: 10 tasks x 5 trials = 50"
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
        --num_trials_per_task 5 \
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
        --run_id_note "exp7-official-delay${DELAY}" \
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

    echo "delay=$DELAY completed"
    echo "Result: $SUCCESS/$TOTAL"
    echo "Failures: $FAILURE"

    grep -E \
      "Total episodes|Total successes|Overall success rate" \
      "$REPORT_DIR/console.log" || true
done

echo
echo "All delay pilot evaluations finished."
