# Robo-VLM-SFT

基于 RoboInter-Data 机器人操作数据集，使用 QLoRA 4-bit 微调 Qwen2.5-VL-7B-Instruct，赋予模型机器人场景中的**技能识别**和**目标定位**能力。

## 项目结构

```
robo-vlm-sft/
├── README.md
├── setup_env.sh                   # 环境搭建脚本
├── download_data.sh               # 数据下载脚本
├── convert_data_demo.py           # 数据转换：LMDB + MP4 → ShareGPT
├── convert_data.py                # 数据转换：LeRobot v2.1 格式（全量数据）
├── configs/
│   └── qwen25_vl_7b_qlora.yaml    # LLaMA-Factory 训练配置
├── scripts/
│   ├── train.sh                   # 训练启动脚本
│   └── inference.py               # 推理与评估脚本
└── data/
    └── register_dataset.py        # 数据集注册到 LLaMA-Factory
```

## 技术方案

- **基础模型**：Qwen2.5-VL-7B-Instruct（8.45B 参数多模态大模型）
- **微调方法**：QLoRA 4-bit（NF4 量化），LoRA rank=64, alpha=128
- **训练框架**：LLaMA-Factory
- **硬件需求**：单卡 GPU 32GB（RTX 5090 / A100 等）

## 快速开始

### 1. 环境搭建

确保已有 PyTorch + CUDA 环境，然后运行：

```bash
bash setup_env.sh
```

安装内容包括 LLaMA-Factory、qwen-vl-utils、bitsandbytes、opencv 等依赖。

### 2. 下载数据

```bash
bash download_data.sh
```

下载 RoboInter-Data demo 子集（~12GB，120 个视频）到 `/root/autodl-tmp/RoboInter-Data/`。

### 3. 数据转换

```bash
python convert_data_demo.py \
    --demo_dir /root/autodl-tmp/RoboInter-Data/Annotation_demo_larger \
    --output_dir /root/robo-vlm-sft/data \
    --frames_per_video 15
```

从 LMDB 标注 + MP4 视频中构建四类多模态对话任务：
- **技能识别**：识别机器人正在执行的操作技能和子任务
- **物体定位**：标注被操作物体的边界框（Qwen2.5-VL 0-1000 格式）
- **夹爪定位**：标注机器人夹爪的边界框
- **场景描述**：综合描述操作场景

### 4. 注册数据集

```bash
python data/register_dataset.py
```

### 5. 开始训练

```bash
bash scripts/train.sh
```

训练配置要点：
- 可训练参数 161M（1.91%），显存占用 ~20GB
- batch_size=2, 梯度累积 8 步, 有效 batch=16
- 学习率 1e-4, cosine scheduler, 3 epochs
- bf16 混合精度 + SDPA 注意力 + gradient checkpointing

### 6. 推理评估

```bash
# 批量评估（微调后模型）
python scripts/inference.py --eval

# 对比原始模型
python scripts/inference.py --eval --adapter_path none

# 单张图片测试
python scripts/inference.py --image_path /path/to/image.jpg
```

## 实验结果

在 200 条验证样本上的评估结果：

| 任务 | 指标 | 原始模型 | 微调后 |
|------|------|---------|--------|
| 技能识别 | Accuracy | 0% | **72%** |
| 目标定位 | Mean IoU | 0.000 | **0.124** |

训练 loss 从 3.79 降至 0.17，eval_loss 0.22，无过拟合。

## 训练配置说明

| 参数 | 值 | 说明 |
|------|-----|------|
| quantization_bit | 4 | NF4 量化 |
| lora_rank | 64 | LoRA 秩 |
| lora_alpha | 128 | LoRA 缩放 |
| lora_target | all | 所有线性层 |
| learning_rate | 1e-4 | 余弦学习率 |
| num_train_epochs | 3 | 训练轮数 |
| per_device_train_batch_size | 2 | 单卡 batch |
| gradient_accumulation_steps | 8 | 梯度累积 |
| cutoff_len | 2048 | 最大序列长度 |
| flash_attn | sdpa | PyTorch 原生注意力 |

## 注意事项

- 该项目在 AutoDL 云服务器上测试通过（PyTorch 2.8 + CUDA 12.8）
- transformers 5.x 需要修复 LLaMA-Factory 的 `visual.py` 中 `qwen2_5_vl` 的 `projector_key`（从 `visual.merger` 改为 `model.visual.merger`）
- demo 子集仅 120 个视频，使用完整 RoboInter-Data 数据集效果会更好
- 可通过 `convert_data.py` 转换 LeRobot v2.1 格式的全量数据
