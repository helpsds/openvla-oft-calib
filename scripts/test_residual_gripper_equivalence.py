"""Check zero-residual equivalence against the official OFT action head."""

from pathlib import Path
import argparse

import torch

from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.residual_gripper_head import (
    ResidualGripperCalibrationHead,
)


def remove_module_prefix(state_dict):
    return {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--action-head-checkpoint",
        required=True,
        type=Path,
    )
    parser.add_argument("--llm-dim", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    state_dict = torch.load(
        args.action_head_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    state_dict = remove_module_prefix(state_dict)

    official = L1RegressionActionHead(
        input_dim=args.llm_dim,
        hidden_dim=args.llm_dim,
        action_dim=7,
    )
    official.load_state_dict(state_dict)
    official.eval()

    residual = ResidualGripperCalibrationHead(
        base_action_head=L1RegressionActionHead(
            input_dim=args.llm_dim,
            hidden_dim=args.llm_dim,
            action_dim=7,
        ),
        hidden_dim=args.llm_dim,
        calibration_dim=128,
    )
    residual.base_action_head.load_state_dict(state_dict)
    residual.eval()

    hidden = torch.randn(2, 8 * 7, args.llm_dim)

    with torch.no_grad():
        official_actions = official.predict_action(hidden)
        residual_actions = residual.predict_action(hidden)
        _, score, delta = residual.predict_components(hidden)

    official_gripper = (
        official_actions[..., 6] >= 0.5
    ).to(residual_actions.dtype)

    arm_max_difference = (
        official_actions[..., :6]
        - residual_actions[..., :6]
    ).abs().max().item()
    gripper_mismatch_count = (
        official_gripper != residual_actions[..., 6]
    ).sum().item()
    residual_abs_max = delta.abs().max().item()

    print("arm_max_difference:", arm_max_difference)
    print("gripper_mismatch_count:", gripper_mismatch_count)
    print("residual_abs_max:", residual_abs_max)
    print("score_shape:", tuple(score.shape))

    assert arm_max_difference == 0.0
    assert gripper_mismatch_count == 0
    assert residual_abs_max == 0.0
    print("Residual gripper equivalence: PASSED")


if __name__ == "__main__":
    main()
