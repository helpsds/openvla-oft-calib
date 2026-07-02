"""Check exact zero-residual equivalence with the official OFT action head."""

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
    parser.add_argument(
        "--llm-dim",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
    )

    args = parser.parse_args()

    if not args.action_head_checkpoint.is_file():
        raise FileNotFoundError(
            args.action_head_checkpoint
        )

    torch.manual_seed(args.seed)

    state_dict = torch.load(
        args.action_head_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    state_dict = remove_module_prefix(state_dict)

    # Official OFT action head.
    official = L1RegressionActionHead(
        input_dim=args.llm_dim,
        hidden_dim=args.llm_dim,
        action_dim=7,
    )
    official.load_state_dict(state_dict)
    official.eval()

    # Residual model initialized from the same official action head.
    residual_base_head = L1RegressionActionHead(
        input_dim=args.llm_dim,
        hidden_dim=args.llm_dim,
        action_dim=7,
    )
    residual_base_head.load_state_dict(state_dict)

    residual = ResidualGripperCalibrationHead(
        base_action_head=residual_base_head,
        hidden_dim=args.llm_dim,
        calibration_dim=128,
        normalized_gripper_threshold=0.0,
        max_residual=0.20,
        gate_temperature=0.20,
    )
    residual.eval()

    hidden = torch.randn(
        2,
        8 * 7,
        args.llm_dim,
    )

    with torch.no_grad():
        official_actions = official.predict_action(hidden)

        residual_actions = residual.predict_action(hidden)

        base_actions, gripper_score, delta = (
            residual.predict_components(hidden)
        )

    all_action_max_difference = (
        official_actions
        - residual_actions
    ).abs().max().item()

    base_action_max_difference = (
        official_actions
        - base_actions
    ).abs().max().item()

    arm_max_difference = (
        official_actions[..., :6]
        - residual_actions[..., :6]
    ).abs().max().item()

    gripper_max_difference = (
        official_actions[..., 6]
        - residual_actions[..., 6]
    ).abs().max().item()

    residual_abs_max = (
        delta.abs().max().item()
    )

    expected_gripper_score = (
        official_actions[..., 6]
        - residual.normalized_gripper_threshold
    )

    gripper_score_max_difference = (
        expected_gripper_score
        - gripper_score
    ).abs().max().item()

    print(
        "all_action_max_difference:",
        all_action_max_difference,
    )
    print(
        "base_action_max_difference:",
        base_action_max_difference,
    )
    print(
        "arm_max_difference:",
        arm_max_difference,
    )
    print(
        "gripper_max_difference:",
        gripper_max_difference,
    )
    print(
        "gripper_score_max_difference:",
        gripper_score_max_difference,
    )
    print(
        "residual_abs_max:",
        residual_abs_max,
    )
    print(
        "action_shape:",
        tuple(residual_actions.shape),
    )
    print(
        "score_shape:",
        tuple(gripper_score.shape),
    )

    assert all_action_max_difference == 0.0
    assert base_action_max_difference == 0.0
    assert arm_max_difference == 0.0
    assert gripper_max_difference == 0.0
    assert gripper_score_max_difference == 0.0
    assert residual_abs_max == 0.0

    print("Residual gripper equivalence: PASSED")


if __name__ == "__main__":
    main()
