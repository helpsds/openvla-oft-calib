"""Non-invasive residual gripper calibration for OpenVLA-OFT.

Repository delta: this is a local calibration extension, not part of baseline
OpenVLA's discrete action path.  It freezes an official OFT L1 head, preserves
arm dimensions 0..5 exactly, and applies only a bounded correction to gripper
dimension 6.  Zero initialization is an explicit compatibility invariant.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK


class ResidualGripperCalibrationHead(nn.Module):
    """Calibrate only the gripper output while preserving the official 7D OFT head.

    The official ``Linear(hidden_dim, 7)`` layer remains a single matrix
    multiplication. The first six arm dimensions are returned unchanged.

    The calibrator predicts a bounded residual for the normalized gripper
    action. A confidence gate suppresses corrections when the official
    gripper output is far from its decision boundary.

    With the final calibrator layer initialized to zero:

        residual == 0
        calibrated_actions == official_actions

    The LIBERO ``bounds_q99`` gripper statistics are [0, 1], so the raw
    threshold 0.5 corresponds to approximately 0 in normalized action space.
    """

    def __init__(
        self,
        base_action_head: L1RegressionActionHead,
        hidden_dim: int = 4096,
        calibration_dim: int = 128,
        normalized_gripper_threshold: float = 0.5,
        max_residual: float = 0.20,
        gate_temperature: float = 0.20,
    ) -> None:
        super().__init__()

        if ACTION_DIM != 7:
            raise ValueError(
                "Residual gripper calibration expects "
                f"ACTION_DIM=7, got {ACTION_DIM}."
            )
        if max_residual <= 0:
            raise ValueError("max_residual must be positive.")
        if gate_temperature <= 0:
            raise ValueError("gate_temperature must be positive.")

        self.base_action_head = base_action_head
        for parameter in self.base_action_head.parameters():
            parameter.requires_grad = False

        self.normalized_gripper_threshold = float(
            normalized_gripper_threshold
        )
        self.max_residual = float(max_residual)
        self.gate_temperature = float(gate_temperature)

        self.calibrator = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, calibration_dim),
            nn.GELU(),
            nn.Linear(calibration_dim, 1),
        )

        # Exact no-op initialization.
        final_layer = self.calibrator[-1]
        nn.init.zeros_(final_layer.weight)
        nn.init.zeros_(final_layer.bias)

        # Optional diagnostics from the latest call.
        self.last_base_actions = None
        self.last_gripper_score = None
        self.last_gripper_residual = None
        self.last_gripper_probability = None
        self.last_uncertainty_gate = None

    def _base_features(
        self,
        actions_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Run the frozen official OFT trunk without changing its structure."""
        batch_size = actions_hidden_states.shape[0]

        features = actions_hidden_states.reshape(
            batch_size,
            NUM_ACTIONS_CHUNK,
            -1,
        )
        features = self.base_action_head.model.layer_norm1(features)
        features = self.base_action_head.model.fc1(features)
        features = self.base_action_head.model.relu(features)

        for block in self.base_action_head.model.mlp_resnet_blocks:
            features = block(features)

        features = self.base_action_head.model.layer_norm2(features)
        return features

    def predict_components(
        self,
        actions_hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return base actions, calibrated gripper score, and applied residual."""
        features = self._base_features(actions_hidden_states)

        # Preserve the official single Linear(hidden_dim -> 7) operation.
        base_actions = self.base_action_head.model.fc2(features)

        # Score relative to the normalized decision boundary.
        base_gripper_score = (
            base_actions[..., 6]
            - self.normalized_gripper_threshold
        )

        raw_residual = self.calibrator(features).squeeze(-1)

        # Bound the residual so calibration cannot dominate the base policy.
        bounded_residual = (
            self.max_residual
            * torch.tanh(raw_residual)
        )

        # Only allow meaningful correction near the official boundary.
        uncertainty_gate = torch.exp(
            -base_gripper_score.detach().float().abs()
            / self.gate_temperature
        ).to(base_gripper_score.dtype)

        residual = uncertainty_gate * bounded_residual
        gripper_score = base_gripper_score + residual

        self.last_base_actions = base_actions.detach()
        self.last_gripper_score = gripper_score.detach()
        self.last_gripper_residual = residual.detach()
        self.last_gripper_probability = torch.sigmoid(
            gripper_score.detach().float()
        )
        self.last_uncertainty_gate = uncertainty_gate.detach()

        return base_actions, gripper_score, residual

    def forward(
        self,
        actions_hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """DDP-compatible training forward."""
        return self.predict_components(actions_hidden_states)

    def predict_action(
        self,
        actions_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Return continuous normalized actions for the official unnormalizer."""
        base_actions, _, residual = self.predict_components(
            actions_hidden_states
        )

        calibrated_actions = base_actions.clone()
        calibrated_actions[..., 6] = (
            base_actions[..., 6] + residual
        )

        return calibrated_actions

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return only the trainable calibrator state."""
        return self.calibrator.state_dict()
