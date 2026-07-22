#!/usr/bin/env bash

set -u

PROJECT=/home/yyz/openvla-oft-calib-v2
BASE=/home/yyz/models/openvla-7b-oft-finetuned-libero-spatial
CKPT_ROOT=$PROJECT/runs/residual_gripper_v2
REPORT_ROOT=$PROJECT/reports/residual_checkpoint_smoke
LOG_ROOT=$PROJECT/experiments/logs/residual_checkpoint_smoke

mkdir -p "$REPORT_ROOT" "$LOG_ROOT"

mapfile -t CHECKPOINTS < <(
    find "$CKPT_ROOT" \
        -maxdepth 1 \
        -type d \
        -name "residual-gripper-continuous-step20--*_chkpt" \
        | sort -V
)

if [ "${#CHECKPOINTS[@]}" -eq 0 ]; then
    echo "No residual checkpoints found in: $CKPT_ROOT"
    exit 1
fi

echo "Found ${#CHECKPOINTS[@]} checkpoints:"
printf '%s\n' "${CHECKPOINTS[@]}"

for CKPT in "${CHECKPOINTS[@]}"; do
    NAME=$(basename "$CKPT")
    STEP=$(echo "$NAME" | sed -E 's/.*--([0-9]+)_chkpt/\1/')

    REPORT_DIR="$REPORT_ROOT/step${STEP}"
    EVAL_LOG_DIR="$LOG_ROOT/step${STEP}"
    CONSOLE_LOG="$REPORT_DIR/console.log"

    mkdir -p "$REPORT_DIR" "$EVAL_LOG_DIR"

    echo
    echo "========================================"
    echo "Evaluating step $STEP"
    echo "Checkpoint: $CKPT"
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
        --component_checkpoint "$CKPT" \
        --task_suite_name libero_spatial \
        --num_trials_per_task 1 \
        --center_crop True \
        --use_l1_regression True \
        --use_decoupled_action_head False \
        --use_residual_gripper_calibration True \
        --residual_gripper_hidden_dim 128 \
        --use_diffusion False \
        --num_images_in_input 2 \
        --use_proprio True \
        --num_open_loop_steps 8 \
        --lora_rank 32 \
        --use_wandb False \
        --seed 7 \
        --local_log_dir "$EVAL_LOG_DIR" \
        --run_id_note "residual-step${STEP}-smoke" \
        > "$CONSOLE_LOG" 2>&1

    EPISODES=$(
        grep "Total episodes:" "$CONSOLE_LOG" \
        | tail -1 \
        | grep -oE '[0-9]+' \
        | tail -1
    )

    SUCCESSES=$(
        grep "Total successes:" "$CONSOLE_LOG" \
        | tail -1 \
        | grep -oE '[0-9]+' \
        | tail -1
    )

    RATE=$(
        grep "Overall success rate:" "$CONSOLE_LOG" \
        | tail -1 \
        | sed -E 's/.*Overall success rate: //'
    )

    echo "Step $STEP: ${SUCCESSES:-0}/${EPISODES:-0}, ${RATE:-unknown}"
done

echo
echo "============== SUMMARY =============="

for CKPT in "${CHECKPOINTS[@]}"; do
    NAME=$(basename "$CKPT")
    STEP=$(echo "$NAME" | sed -E 's/.*--([0-9]+)_chkpt/\1/')
    LOG="$REPORT_ROOT/step${STEP}/console.log"

    EPISODES=$(
        grep "Total episodes:" "$LOG" 2>/dev/null \
        | tail -1 \
        | grep -oE '[0-9]+' \
        | tail -1
    )

    SUCCESSES=$(
        grep "Total successes:" "$LOG" 2>/dev/null \
        | tail -1 \
        | grep -oE '[0-9]+' \
        | tail -1
    )

    RATE=$(
        grep "Overall success rate:" "$LOG" 2>/dev/null \
        | tail -1 \
        | sed -E 's/.*Overall success rate: //'
    )

    printf "step %-4s  %s/%s  %s\n" \
        "$STEP" \
        "${SUCCESSES:-0}" \
        "${EPISODES:-0}" \
        "${RATE:-not-finished}"
done
