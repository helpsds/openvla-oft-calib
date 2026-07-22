"""Continuous action heads used instead of baseline VLM token generation.

Repository delta: the baseline ``openvla`` predicts discretized action tokens.
OFT adds L1-regression and diffusion heads that consume action-token hidden
states and emit a full continuous action chunk.  This local branch additionally
contains decoupled arm/gripper variants used by the gripper experiments.
"""

import math

import numpy as np
import torch
import torch.nn as nn
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from prismatic.vla.constants import ACTION_DIM, ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX, NUM_ACTIONS_CHUNK, PROPRIO_DIM, STOP_INDEX


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sine- and cosine-based positional encoding that produces embeddings of a batch of timesteps.

    For example, at train time, the input might be a batch of 32 randomly sampled diffusion timesteps -> shape (32,)
    Then the output would be a batch of 32 timestep embeddings -> shape (32, D)

    Adapted from: https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/model/diffusion/positional_embedding.py
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim  # dimensionality of the positional encoding

    def forward(self, x):
        # x: (batch_size,)
        device = x.device
        assert self.dim % 2 == 0, f"# dimensions must be even but got {self.dim}"
        half_dim = self.dim // 2
        exponent = torch.arange(half_dim, device=device) * -math.log(10000) / (half_dim - 1)  # shape: (D/2,)
        emb = torch.exp(exponent)  # shape: (D/2,)
        emb = x[:, None] * emb[None, :]  # shape: (batch_size, 1) * (1, D/2) -> (batch_size, D/2)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)  # shape: (batch_size, D)
        return emb


class MLPResNetBlock(nn.Module):
    """One MLP ResNet block with a residual connection."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.ffn = nn.Sequential(  # feedforward network, similar to the ones in Transformers
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
        )

    def forward(self, x):
        # x: (batch_size, hidden_dim)
        # We follow the module ordering of "Pre-Layer Normalization" feedforward networks in Transformers as
        # described here: https://arxiv.org/pdf/2002.04745.pdf
        identity = x
        x = self.ffn(x)
        x = x + identity
        return x


class MLPResNet(nn.Module):
    """MLP with residual connection blocks."""
    def __init__(self, num_blocks, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.mlp_resnet_blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.mlp_resnet_blocks.append(MLPResNetBlock(dim=hidden_dim))
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x: (batch_size, input_dim)
        x = self.layer_norm1(x)  # shape: (batch_size, input_dim)
        x = self.fc1(x)  # shape: (batch_size, hidden_dim)
        x = self.relu(x)  # shape: (batch_size, hidden_dim)
        for block in self.mlp_resnet_blocks:
            x = block(x)  # shape: (batch_size, hidden_dim)
        x = self.layer_norm2(x)  # shape: (batch_size, hidden_dim)
        x = self.fc2(x)  # shape: (batch_size, output_dim)
        return x


class L1RegressionActionHead(nn.Module):
    """Simple MLP-based action head that generates continuous actions via L1 regression."""
    def __init__(
        self,
        input_dim=4096,
        hidden_dim=4096,
        action_dim=7,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.model = MLPResNet(
            num_blocks=2, input_dim=input_dim*ACTION_DIM, hidden_dim=hidden_dim, output_dim=action_dim
        )
    
    def forward_features(self, actions_hidden_states):
        batch_size = actions_hidden_states.shape[0]
        x = actions_hidden_states.reshape(
            batch_size,
            NUM_ACTIONS_CHUNK,
            -1,
        )
        x = self.model.layer_norm1(x)
        x = self.model.fc1(x)
        x = self.model.relu(x)
        for block in self.model.mlp_resnet_blocks:
            x = block(x)
        x = self.model.layer_norm2(x)
        return x

    def predict_action(self, actions_hidden_states):
        features = self.forward_features(actions_hidden_states)
        return self.model.fc2(features)

class DecoupledActionHead(nn.Module):
    """
    Continuous arm regression plus an independent binary gripper classifier.

    The seven action-token hidden states for each chunk step are flattened into
    one feature vector, matching the original OFT L1 head. A shared MLP trunk
    then feeds two lightweight output layers:
      - six continuous arm dimensions;
      - one gripper logit.

    This preserves the original OFT representation capacity without duplicating
    the large input projection.
    """

    def __init__(
        self,
        input_dim=4096,
        hidden_dim=4096,
        arm_dim=6,
        gripper_threshold=0.5,
    ):
        super().__init__()
        self.arm_dim = arm_dim
        self.gripper_threshold = gripper_threshold

        flattened_input_dim = input_dim * ACTION_DIM
        self.layer_norm1 = nn.LayerNorm(flattened_input_dim)
        self.fc1 = nn.Linear(flattened_input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.mlp_resnet_blocks = nn.ModuleList(
            [MLPResNetBlock(dim=hidden_dim) for _ in range(2)]
        )
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.arm_head = nn.Linear(hidden_dim, arm_dim)
        self.gripper_head = nn.Linear(hidden_dim, 1)

        self.last_gripper_logits = None
        self.last_gripper_probs = None

    def _encode(self, actions_hidden_states):
        batch_size = actions_hidden_states.shape[0]
        x = actions_hidden_states.reshape(batch_size, NUM_ACTIONS_CHUNK, -1)
        x = self.layer_norm1(x)
        x = self.fc1(x)
        x = self.relu(x)
        for block in self.mlp_resnet_blocks:
            x = block(x)
        return self.layer_norm2(x)

    def predict_components(self, actions_hidden_states):
        features = self._encode(actions_hidden_states)
        arm_actions = self.arm_head(features)
        gripper_logits = self.gripper_head(features).squeeze(-1)
        return arm_actions, gripper_logits

    def predict_action(self, actions_hidden_states):
        arm_actions, gripper_logits = self.predict_components(actions_hidden_states)
        # Compute probabilities in FP32 for diagnostics only.
        gripper_probs = torch.sigmoid(gripper_logits.float())

        # The migrated official OFT output has already been shifted by -0.5,
        # so zero is the exact execution boundary. Threshold the raw score
        # directly to avoid BF16 sigmoid rounding near 0.5.
        gripper_actions = (
            gripper_logits >= 0.0
        ).to(dtype=arm_actions.dtype)

        self.last_gripper_logits = gripper_logits.detach()
        self.last_gripper_probs = gripper_probs.detach()

        return torch.cat([arm_actions, gripper_actions.unsqueeze(-1)], dim=-1)

    @torch.no_grad()
    def initialize_from_l1_state_dict(self, state_dict):
        """Initialize from an official OFT L1 action-head checkpoint.

        The shared trunk is copied exactly. The original seven-dimensional final
        layer is split into a six-dimensional arm layer and a one-dimensional
        gripper-logit layer, so the pre-training predictions are preserved before
        the new BCE objective is applied.
        """
        if any(key.startswith("module.") for key in state_dict):
            state_dict = {
                key.removeprefix("module."): value
                for key, value in state_dict.items()
            }

        source_prefix = "model."
        self.layer_norm1.load_state_dict(
            {
                "weight": state_dict[source_prefix + "layer_norm1.weight"],
                "bias": state_dict[source_prefix + "layer_norm1.bias"],
            }
        )
        self.fc1.load_state_dict(
            {
                "weight": state_dict[source_prefix + "fc1.weight"],
                "bias": state_dict[source_prefix + "fc1.bias"],
            }
        )
        self.layer_norm2.load_state_dict(
            {
                "weight": state_dict[source_prefix + "layer_norm2.weight"],
                "bias": state_dict[source_prefix + "layer_norm2.bias"],
            }
        )

        for index, block in enumerate(self.mlp_resnet_blocks):
            prefix = source_prefix + f"mlp_resnet_blocks.{index}."
            block.load_state_dict(
                {
                    key.removeprefix(prefix): value
                    for key, value in state_dict.items()
                    if key.startswith(prefix)
                }
            )

        output_weight = state_dict[source_prefix + "fc2.weight"]
        output_bias = state_dict[source_prefix + "fc2.bias"]
        if output_weight.shape[0] != ACTION_DIM:
            raise ValueError(
                f"Expected {ACTION_DIM} L1 output rows, got {output_weight.shape[0]}"
            )

        self.arm_head.weight.copy_(output_weight[: self.arm_dim])
        self.arm_head.bias.copy_(output_bias[: self.arm_dim])
        self.gripper_head.weight.copy_(output_weight[self.arm_dim : self.arm_dim + 1])
        # Official OFT regresses gripper values in [0, 1] and uses 0.5
        # as the binary decision boundary. Convert the regression output into
        # a logit whose zero point corresponds exactly to that boundary.
        self.gripper_head.bias.copy_(
            output_bias[self.arm_dim : self.arm_dim + 1] - 0.5
        )



class ResidualGripperCalibrationHead(nn.Module):
    def __init__(
        self,
        base_action_head,
        hidden_dim=4096,
        calibration_dim=128,
    ):
        super().__init__()

        self.base_action_head = base_action_head

        for parameter in self.base_action_head.parameters():
            parameter.requires_grad = False

        self.calibrator = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, calibration_dim),
            nn.GELU(),
            nn.Linear(calibration_dim, 1),
        )

        # 零初始化：初始时严格不改变官方模型
        nn.init.zeros_(self.calibrator[-1].weight)
        nn.init.zeros_(self.calibrator[-1].bias)

    def predict_components(self, actions_hidden_states):
        features = self.base_action_head.forward_features(
            actions_hidden_states
        )

        base_actions = self.base_action_head.fc2(features)

        delta = self.calibrator(
            features
        ).squeeze(-1)

        gripper_score = (
            base_actions[..., 6] - 0.5 + delta
        )

        return base_actions, gripper_score, delta

    def predict_action(self, actions_hidden_states):
        base_actions, gripper_score, _ = (
            self.predict_components(
                actions_hidden_states
            )
        )

        gripper_action = (
            gripper_score >= 0.0
        ).to(base_actions.dtype)

        return torch.cat(
            [
                base_actions[..., :6],
                gripper_action.unsqueeze(-1),
            ],
            dim=-1,
        )

class NoisePredictionModel(nn.Module):
    """
    Diffusion noise prediction model that takes an observation embedding (which fuses the
    noisy action, diffusion timestep, and image-language observation embeddings) and
    outputs a noise prediction.
    """

    def __init__(
        self,
        transformer_hidden_dim,  # Transformer hidden embedding size
        hidden_dim,  # MLP hidden size
        action_dim=7,  # action dimensionality
    ):
        super().__init__()
        self.mlp_resnet = MLPResNet(
            num_blocks=2,
            input_dim=transformer_hidden_dim,
            hidden_dim=hidden_dim,
            output_dim=action_dim,
        )

    def forward(
        self,
        obs,
    ):
        # obs: observation embeddings to condition the generation on
        # - shape: (batch_size, chunk_len, rearranged_hidden_dim=action_dim*hidden_dim)
        #
        # output: predicted noise
        # - shape: (batch_size, action_dim)
        output = self.mlp_resnet(obs)
        return output


class DiffusionActionHead(nn.Module):
    """
    Simple MLP-based action head that generates continuous actions via conditional denoising diffusion process.

    Loosely inspired by: https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/model/diffusion/transformer_for_diffusion.py
    """

    def __init__(
        self,
        input_dim=4096,
        hidden_dim=4096,
        action_dim=7,
        num_diffusion_steps_train=50,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.noise_predictor = NoisePredictionModel(
            transformer_hidden_dim=hidden_dim*ACTION_DIM, hidden_dim=hidden_dim, action_dim=action_dim
        )
        self.num_diffusion_steps_train = num_diffusion_steps_train
        self.noise_scheduler = DDIMScheduler(num_train_timesteps=num_diffusion_steps_train, beta_schedule="squaredcos_cap_v2")
        self.time_encoder = SinusoidalPositionalEncoding(dim=hidden_dim)

    def sample_noisy_actions(self, ground_truth_actions):
        """
        Samples noise and applies noise to ground-truth actions to produce noisy actions, which are
        used as input in the noise prediction network. Returns noise, noisy actions, and the
        corresponding diffusion timestep embeddings.
        """
        # ground_truth_actions: ground-truth actions
        # - shape: (batch_size, chunk_len, action_dim)
        batch_size = ground_truth_actions.shape[0]
        device = ground_truth_actions.device
        # Sample random noise with shape equal to actions, used for closed-form forward diffusion.
        noise = torch.randn(size=(batch_size, NUM_ACTIONS_CHUNK, ACTION_DIM), device=device, dtype=ground_truth_actions.dtype)  # (B, chunk_len, action_dim)
        # Sample random diffusion timesteps (one for each action in batch).
        timesteps = torch.randint(
            low=0, high=self.noise_scheduler.config.num_train_timesteps, size=(batch_size,), device=device
        )
        # Add noise to clean actions according to the magnitude at each diffusion timestep via
        # closed-form forward diffusion.
        noisy_actions = self.noise_scheduler.add_noise(ground_truth_actions, noise, timesteps)  # (B, chunk_len, action_dim)

        # Get diffusion timestep embeddings as well
        diffusion_timestep_embeddings = self.time_encoder(timesteps).to(noisy_actions.dtype).to(noisy_actions.device)  # (B, llm_dim)
        diffusion_timestep_embeddings = diffusion_timestep_embeddings.unsqueeze(1)  # (B, 1, llm_dim)

        return_dict = dict(
            noise=noise,
            noisy_actions=noisy_actions,
            diffusion_timestep_embeddings=diffusion_timestep_embeddings,
        )

        return return_dict

    def predict_noise(self, actions_hidden_states):
        """
        Given a batch of last hidden Transformer layer embeddings (which fuse the vision-language observation embeddings,
        noisy action embeddings, and diffusion timestep embedding), predicts the noise applied to the actions.
        """
        # actions_hidden_states: last hidden states of Transformer corresponding to action tokens in sequence
        # - shape: (batch_size, chunk_len * action_dim, hidden_dim)
        batch_size = actions_hidden_states.shape[0]
        device = actions_hidden_states.device
        rearranged_actions_hidden_states = actions_hidden_states.reshape(batch_size, NUM_ACTIONS_CHUNK, -1)  # (batch_size, chunk_len, action_dim * hidden_dim)
        # Get diffusion model's noise prediction.
        noise_pred = self.noise_predictor(rearranged_actions_hidden_states)
        return noise_pred
