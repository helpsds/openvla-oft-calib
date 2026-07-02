"""Non-invasive residual gripper calibration for OpenVLA-OFT."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK


class ResidualGripperCalibrationHead(nn.Module):
    """Freeze the official 7D OFT head and calibrate only its gripper score.

    The official ``Linear(hidden_dim, 7)`` output layer is preserved as a
    single matrix multiplication.  The first six arm dimensions are returned
    unchanged.  A zero-initialized residual network adjusts only the seventh
    gripper dimension.

    At initialization:
        delta == 0
        gripper_score == official_gripper - 0.5

    Therefore the execution boundary is identical to the official OFT rule:
        official_gripper >= 0.5
        <=> gripper_score >= 0
    """

    def __init__(
        self,
        base_action_head: L1RegressionActionHead,
        hidden_dim: int = 4096,
        calibration_dim: int = 128,
    ) -> None:
        super().__init__()
        if ACTION_DIM != 7:
            raise ValueError(
                f"Residual gripper calibration expects ACTION_DIM=7, got {ACTION_DIM}."
            )

        self.base_action_head = base_action_head
        for parameter in self.base_action_head.parameters():
            parameter.requires_grad = False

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

        self.last_base_actions = None
        self.last_gripper_score = None
        self.last_gripper_residual = None
        self.last_gripper_probability = None

    def _base_features(self, actions_hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the frozen official OFT trunk without changing its computation."""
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
        features = self._base_features(actions_hidden_states)

        # Preserve the original single Linear(hidden_dim -> 7) operation.
        base_actions = self.base_action_head.model.fc2(features)

        residual = self.calibrator(features).squeeze(-1)
        gripper_score = base_actions[..., 6] - 0.5 + residual

        self.last_base_actions = base_actions.detach()
        self.last_gripper_score = gripper_score.detach()
        self.last_gripper_residual = residual.detach()
        self.last_gripper_probability = torch.sigmoid(
            gripper_score.detach().float()
        )

        return base_actions, gripper_score, residual

    def forward(
        self,
        actions_hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """DDP-compatible training forward."""
        return self.predict_components(actions_hidden_states)

    def predict_action(self, actions_hidden_states: torch.Tensor) -> torch.Tensor:
        base_actions, gripper_score, _ = self.predict_components(
            actions_hidden_states
        )

        # Return [0, 1], matching the official LIBERO evaluation interface.
        gripper_action = (gripper_score >= 0.0).to(base_actions.dtype)

        return torch.cat(
            [
                base_actions[..., :6],
                gripper_action.unsqueeze(-1),
            ],
            dim=-1,
        )

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return only the trainable calibrator state."""
        return self.calibrator.state_dict()
