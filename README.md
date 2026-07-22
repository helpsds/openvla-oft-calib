# Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success

**Project website: https://openvla-oft.github.io/**

**Paper: https://arxiv.org/abs/2502.19645**

**Summary video: https://youtu.be/T3Zkkr_NTSA**

## 与原始 `openvla` 仓库的差异

本目录以 `/data/home/yyz/openvla` 为比较基线。它不是在原始离散动作 OpenVLA
上增加几个参数，而是引入了 **OpenVLA-OFT 连续动作训练/推理链路**，并在此基础上
加入了本地的 **residual gripper calibration（夹爪残差校准）** 实验。为便于审查，
关键差异文件的模块注释中均使用 `Repository delta` 标明该文件承担的改动。

### 1. 模型与动作表示

| 文件 | 相对原始仓库的改动 |
| --- | --- |
| `prismatic/models/action_heads.py` | 新增 L1 连续回归、扩散动作头及手臂/夹爪解耦动作头，替代只依赖自回归离散 action token 的输出方式。 |
| `prismatic/models/projectors.py` | 新增 proprio projector 和 diffusion noisy-action projector，将额外连续输入投影到 LLM embedding 空间。 |
| `prismatic/models/film_vit_wrapper.py` | 新增 FiLM 语言条件化视觉骨干，可用语言 embedding 调制 ViT patch features。 |
| `prismatic/models/residual_gripper_head.py` | 本地扩展：冻结官方 7D OFT 动作头，仅对第 7 维夹爪输出施加有界、置信度门控的残差。零初始化时与基础 OFT 输出严格一致。 |
| `prismatic/extern/hf/modeling_prismatic.py` | HF 模型前向与动作预测支持多相机图像、proprio token、FiLM、L1/diffusion action head、动作 chunk 和连续动作反归一化。 |
| `prismatic/vla/constants.py` | 集中定义 LIBERO、ALOHA、Bridge 的动作维度、chunk 长度、proprio 维度和归一化方式。 |
| `prismatic/models/vlas/openvla.py` | 轻量 wrapper 的行为与 OFT 连续动作路径对齐；主要连续动作逻辑移至 HF 模型和 action head。 |
| `prismatic/vla/action_tokenizer.py` | 不再保留原始目录中的实验性 tokenizer 扩展，离散 tokenizer 只承担兼容路径。 |

连续动作推理的数据流如下：

```text
多相机图像 ──> vision backbone ─┐
语言指令 ──> LLM embeddings ────┼─> action-token hidden states
proprio ──> projector ───────────┘               │
                                                  ├─> L1 action head ─> action chunk
                                                  └─> diffusion head ─> action chunk
                                                               │
                                              可选 gripper residual calibration
```

### 2. 训练链路

| 文件 | 相对原始仓库的改动 |
| --- | --- |
| `vla-scripts/finetune.py` | 从基础 LoRA 微调扩展为 OFT 主训练入口；支持 L1/diffusion loss、action chunk、proprio、FiLM、额外相机、独立组件 checkpoint，以及仅训练夹爪校准器。 |
| `prismatic/training/train_utils.py` | 新增当前动作/未来动作 token mask 和训练指标工具。 |
| `prismatic/training/strategies/base_strategy.py` | 调整训练策略以适配新的批数据字段与组件保存方式。 |
| `prismatic/util/data_utils.py` | collator 支持 OFT 所需的额外观测和连续动作字段。 |
| `vla-scripts/merge_lora_weights_and_save.py` | 新增 LoRA 权重合并和可部署模型导出脚本。 |

Residual gripper 模式刻意冻结基础 action head，只优化小型 calibrator。其目标是保持
前六个机械臂动作维度不变，并限制夹爪修正幅度，降低校准破坏基础策略的风险。

### 3. 数据管线

以下文件共同把 RLDS 样本从“单步离散动作”扩展为“历史观测 + 未来动作 chunk”，
并增加多相机、proprio、无操作过滤和不同机器人平台的数据配置：

- `prismatic/vla/datasets/datasets.py`
- `prismatic/vla/datasets/rlds/dataset.py`
- `prismatic/vla/datasets/rlds/traj_transforms.py`
- `prismatic/vla/datasets/rlds/oxe/{configs,materialize,mixtures,transforms}.py`
- `prismatic/vla/datasets/rlds/utils/data_utils.py`

这些改动会改变 batch 字段、tensor shape 和归一化统计，不能直接假定与原始仓库的
训练 checkpoint 或自定义数据加载器完全兼容。

### 4. 推理与评估

| 文件 | 相对原始仓库的改动 |
| --- | --- |
| `experiments/robot/openvla_utils.py` | 统一加载 VLA、processor、action head、proprio/noisy-action projector 和 residual calibrator，并执行连续动作推理。 |
| `experiments/robot/robot_utils.py` | 通用执行循环改为缓存和消费 action chunk。 |
| `experiments/robot/libero/run_libero_eval.py` | LIBERO 评估支持双相机、proprio、open-loop chunk、夹爪阈值/延迟/迟滞及 residual calibration 实验。 |
| `experiments/robot/libero/libero_utils.py` | LIBERO 图像与环境辅助函数适配 OFT 观测格式。 |
| `experiments/robot/aloha/` | 新增 ALOHA 真机数据预处理、环境和评估支持。 |
| `vla-scripts/deploy.py` | 部署服务适配 OFT 配置和 chunked continuous actions。 |

### 5. 本地实验文件与非源码产物

`scripts/run_exp*.sh`、`scripts/eval_residual_checkpoints.sh`、
`scripts/compare_oft_v2.py` 和 `scripts/test_residual_gripper_equivalence.py` 是本地实验/验证入口。
`experiments/logs/`、`reports/`、`rollouts/`、`runs/`、`wandb/`、`*.before_*`
以及 `*.pyc` 属于运行产物或历史备份，不是原始 OpenVLA 源码差异的一部分。

### 6. 兼容性注意事项

- `ACTION_DIM`、`NUM_ACTIONS_CHUNK`、`PROPRIO_DIM` 必须与机器人平台及 checkpoint 一致。
- `use_l1_regression` 与 `use_diffusion` 是互斥的动作生成路径。
- 启用 residual gripper calibration 时，基础 L1 action-head checkpoint 仍然是必需的。
- 训练和推理必须使用一致的 action/proprio normalization statistics。
- 原始仓库中的 CalibVLA 离散 tokenizer、temperature scaling 和 soft decoder 实验没有合并到 OFT 主路径。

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
