# Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success

**Project website: https://openvla-oft.github.io/**

**Paper: https://arxiv.org/abs/2502.19645**

**Summary video: https://youtu.be/T3Zkkr_NTSA**

## 本项目相对 OpenVLA-OFT 的改动

> **基线更正：** 本项目不是直接基于原始 OpenVLA 修改，而是基于官方
> **OpenVLA-OFT** 仓库继续开发。当前本地比较基线为
> `/data/home/yyz/openvla-oft-calib`，基线提交为 `e4287e9`；本目录对应
> `calibvla-oft-v2-impl` 分支。

OpenVLA-OFT 已经提供多相机视觉与 proprio 输入、连续动作 chunk、L1/Diffusion
Action Head、FiLM、LoRA 微调以及 LIBERO/ALOHA 训练评估能力。这些是继承自官方
OpenVLA-OFT 的能力，不属于本项目新增内容。

本项目的主要工作是在不破坏官方 OFT 策略的前提下，增加
**residual gripper calibration（夹爪残差校准）**，并完善对应的训练、加载、评估和
回归验证工具链。

### 1. 夹爪残差校准

新增 `prismatic/models/residual_gripper_head.py`：

- 冻结官方 OFT 的 7D L1 Action Head；
- 保持前 6 个机械臂动作维度完全不变；
- 只对第 7 维夹爪动作预测一个小型可学习残差；
- 使用 `tanh` 限制最大修正幅度，避免校准器主导基础策略；
- 使用置信度门控，仅在官方夹爪输出接近决策边界时施加强修正；
- 校准器最后一层采用零初始化，未训练时输出与官方 OFT 严格一致；
- 在连续归一化动作空间中完成校准，再复用官方 OFT 的反归一化流程。

```text
官方 OFT action chunk
        │
        ├── arm dimensions 0..5 ─────────────────────────> 原样输出
        │
        └── gripper dimension 6
                    + uncertainty_gate × bounded_residual ─> 校准后夹爪动作
```

`prismatic/models/action_heads.py` 同时增加了动作头中间特征复用和实验性的
`DecoupledActionHead`。早期解耦方案出现性能回退后，最终方案改为保留官方 7D
输出层，只外挂残差夹爪校准器。

### 2. 训练流程

`vla-scripts/finetune.py` 新增 residual-gripper-only 训练模式：

- `use_residual_gripper_calibration`：启用夹爪残差训练；
- `residual_gripper_hidden_dim`：设置校准器隐藏层宽度；
- `residual_gripper_reg_weight`：约束残差幅度的正则权重；
- 从官方 OFT checkpoint 初始化基础 Action Head；
- 冻结 VLA、LoRA 和基础 Action Head，优化器只更新 calibrator；
- 独立记录残差损失、平均幅度和最大幅度；
- 分别保存基础 `action_head` 与 `gripper_calibrator` checkpoint；
- 支持从本地最新组件 checkpoint 恢复训练。

### 3. 推理与组件加载

`experiments/robot/openvla_utils.py` 增加：

- `component_checkpoint`，允许基础 VLA 与 OFT 组件从不同位置加载；
- action head、proprio projector 和 gripper calibrator 的严格 checkpoint 查找；
- residual 模式下对基础 L1 head 和 calibrator 的组合加载；
- calibrator 缺失时使用零残差初始化，从而回退到官方 OFT 行为；
- residual 与 decoupled 两种实验动作头的互斥检查。

### 4. LIBERO 评估与实验工具

`experiments/robot/libero/run_libero_eval.py` 增加 residual calibration 配置和仅作用于
夹爪维度的延迟队列，用于比较官方 OFT、残差校准、阈值、迟滞和不同夹爪延迟策略。

新增实验脚本：

- `scripts/test_residual_gripper_equivalence.py`：验证零残差等价性、前六维动作不变及 checkpoint 加载；
- `scripts/compare_oft_v2.py`：生成官方 OFT 与 v2 的成对评估结果；
- `scripts/eval_residual_checkpoints.sh`：批量评估不同训练步数的 calibrator；
- `scripts/run_exp1_step20.sh`：执行官方、零残差和训练后残差的无回归对照；
- `scripts/run_exp7_delay_pilot.sh`、`scripts/run_exp7_delay_search.sh`：执行夹爪延迟实验。

### 5. 当前实验结果

LIBERO nominal no-regression 实验共评估 200 个 episode：

| 方法 | 成功数 | 成功率 | 相对官方新增失败 |
| --- | ---: | ---: | ---: |
| 官方 OpenVLA-OFT | 199/200 | 99.5% | — |
| Zero Residual | 199/200 | 99.5% | 0 |
| Residual Step-20 | 199/200 | 99.5% | 0 |

结果表明最终 residual 方案保持了官方 OFT 的 nominal 性能，并满足零初始化兼容性和
前六维动作不变的设计目标。该实验验证的是**无回归兼容性**；当前结果不表示整体任务
成功率已经超过官方 OFT。

### 6. 兼容性与仓库管理

- residual 模式目前面向 LIBERO 7D 动作，其中第 7 维为夹爪；
- 基础 L1 Action Head checkpoint 是 residual 模式的必要输入；
- 训练与推理必须使用一致的 action/proprio normalization statistics；
- `component_checkpoint` 中同类组件最多只能存在一个目标 checkpoint；
- `runs/`、`reports/`、`experiments/logs/`、模型权重和调试备份均由 `.gitignore` 排除；
- README 中未列出的 OFT 模型、数据和部署能力默认继承自官方 OpenVLA-OFT。

## System Requirements

Inference:
* 1 GPU with ~16 GB VRAM for LIBERO sim benchmark tasks
* 1 GPU with ~18 GB VRAM for ALOHA robot tasks

Training:
* Between 1-8 GPUs with 27-80 GB, depending on the desired training setup (with default bfloat16 data type). See [this FAQ on our project website](https://openvla-oft.github.io/#train-compute) for details.

## Quick Start

First, set up a conda environment (see instructions in [SETUP.md](SETUP.md)).

Then, run the Python script below to download a pretrained OpenVLA-OFT checkpoint and run inference to generate an action chunk:

```python
import pickle
from experiments.robot.libero.run_libero_eval import GenerateConfig
from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, get_vla, get_vla_action
from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM

# Instantiate config (see class GenerateConfig in experiments/robot/libero/run_libero_eval.py for definitions)
cfg = GenerateConfig(
    pretrained_checkpoint = "moojink/openvla-7b-oft-finetuned-libero-spatial",
    use_l1_regression = True,
    use_diffusion = False,
    use_film = False,
    num_images_in_input = 2,
    use_proprio = True,
    load_in_8bit = False,
    load_in_4bit = False,
    center_crop = True,
    num_open_loop_steps = NUM_ACTIONS_CHUNK,
    unnorm_key = "libero_spatial_no_noops",
)

# Load OpenVLA-OFT policy and inputs processor
vla = get_vla(cfg)
processor = get_processor(cfg)

# Load MLP action head to generate continuous actions (via L1 regression)
action_head = get_action_head(cfg, llm_dim=vla.llm_dim)

# Load proprio projector to map proprio to language embedding space
proprio_projector = get_proprio_projector(cfg, llm_dim=vla.llm_dim, proprio_dim=PROPRIO_DIM)

# Load sample observation:
#   observation (dict): {
#     "full_image": primary third-person image,
#     "wrist_image": wrist-mounted camera image,
#     "state": robot proprioceptive state,
#     "task_description": task description,
#   }
with open("experiments/robot/libero/sample_libero_spatial_observation.pkl", "rb") as file:
    observation = pickle.load(file)

# Generate robot action chunk (sequence of future actions)
actions = get_vla_action(cfg, vla, processor, observation, observation["task_description"], action_head, proprio_projector)
print("Generated action chunk:")
for act in actions:
    print(act)
```

## Installation

See [SETUP.md](SETUP.md) for instructions on setting up the conda environment.

## Training and Evaluation

See [LIBERO.md](LIBERO.md) for fine-tuning/evaluating on LIBERO simulation benchmark task suites.

See [ALOHA.md](ALOHA.md) for fine-tuning/evaluating on real-world ALOHA robot tasks.

## Support

If you run into any issues, please open a new GitHub issue. If you do not receive a response within 2 business days, please email Moo Jin Kim (moojink@cs.stanford.edu) to bring the issue to his attention.

## Citation

If you use our code in your work, please cite [our paper](https://arxiv.org/abs/2502.19645):

```bibtex
@article{kim2025fine,
  title={Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success},
  author={Kim, Moo Jin and Finn, Chelsea and Liang, Percy},
  journal={arXiv preprint arXiv:2502.19645},
  year={2025}
}
```
