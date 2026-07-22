#!/usr/bin/env bash
set -euo pipefail

PROJECT=/home/yyz/openvla-oft-calib-v2
BASE=/home/yyz/models/openvla-7b-oft-finetuned-libero-spatial
STEP20=$PROJECT/runs/residual_gripper_v3/residual-gripper-v3-step20--20_chkpt
REPORT_ROOT=$PROJECT/reports/exp1_step20
LOG_ROOT=$PROJECT/experiments/logs/exp1_step20

mkdir -p "$REPORT_ROOT" "$LOG_ROOT"

run_eval() {
    local NAME=$1
    local COMPONENT=$2
    local USE_RESIDUAL=$3

    local REPORT_DIR="$REPORT_ROOT/$NAME"
    local LOCAL_LOG_DIR="$LOG_ROOT/$NAME"

    mkdir -p "$REPORT_DIR" "$LOCAL_LOG_DIR"

    echo "========================================"
    echo "Running: $NAME"
    echo "Component: $COMPONENT"
    echo "Residual: $USE_RESIDUAL"
    echo "========================================"

    CUDA_VISIBLE_DEVICES=2 \
    TOKENIZERS_PARALLELISM=false \
    MUJOCO_GL=egl \
    HF_HOME=/home/yyz/.cache/huggingface \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    python -u "$PROJECT/experiments/robot/libero/run_libero_eval.py" \
      --pretrained_checkpoint "$BASE" \
      --component_checkpoint "$COMPONENT" \
      --task_suite_name libero_spatial \
      --num_trials_per_task 20 \
      --center_crop True \
      --use_l1_regression True \
      --use_decoupled_action_head False \
      --use_residual_gripper_calibration "$USE_RESIDUAL" \
      --residual_gripper_hidden_dim 128 \
      --use_diffusion False \
      --num_images_in_input 2 \
      --use_proprio True \
      --num_open_loop_steps 8 \
      --lora_rank 32 \
      --use_wandb False \
      --seed 7 \
      --local_log_dir "$LOCAL_LOG_DIR" \
      --run_id_note "exp1-step20-$NAME" \
      > "$REPORT_DIR/console.log" 2>&1

    grep -E \
      "Total episodes|Total successes|Overall success rate" \
      "$REPORT_DIR/console.log" || true
}

run_eval official "$BASE" False
run_eval zero_residual "$BASE" True
run_eval residual_step20 "$STEP20" True

echo "Experiment 1 finished."
