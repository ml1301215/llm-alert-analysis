# LLM Alert Analysis — Security Alert Classification with QLoRA + GRPO

Fine-tuning Qwen3-30B-A3B for automated security alert triage, built during an internship at Chengting Technology / Vulfocus (2025.10–2025.12).

## Overview

Security operations teams handle large volumes of alerts daily. This project fine-tunes a 30B-parameter MoE model (Qwen3-30B-A3B) in two stages — supervised fine-tuning with QLoRA and reinforcement learning alignment with GRPO — to classify whether security alerts should be **retained** (高危, requires investigation) or **filtered** (低危, routine noise).

**Results**: >90% classification accuracy on held-out evaluation set. Deployed to production at Chengting Technology.

## Architecture

```
Stage 1: QLoRA Supervised Fine-Tuning
  Qwen3-30B-A3B (base)
      │
      ▼  QLoRA (4-bit NF4, r=64, α=128, FSDP distributed)
  SFT checkpoint

Stage 2: GRPO Reinforcement Learning
  SFT checkpoint
      │
      ▼  GRPO (group-based reward, no value network)
  Production model
```

## Requirements

- **OS**: Linux 64-bit
- **Python**: 3.12.3
- **CUDA**: 12.0
- **Training framework**: LLaMA-Factory
- **Hardware**: ≥8 GPUs (A100/H100 recommended, ≥24GB VRAM each)

## Project Structure

```
├── configs/
│   ├── qwen3-qlora.yaml          # Main QLoRA training config
│   ├── fsdp_config.yaml          # FSDP distributed training
│   ├── deepspeed_zero2.yaml      # DeepSpeed Zero2 alternative
│   ├── qwen3-qlora-eval.yaml     # Evaluate fine-tuned model
│   ├── qwen3-eval.yaml           # Evaluate base model
│   ├── merge_qwen3_30b_lora.yaml # Merge LoRA weights
│   └── qwen3-merged-eval.yaml    # Evaluate merged model
├── data/
│   └── dataset_info.json         # Dataset schema (LLaMA-Factory format)
├── train_fsdp.sh                 # Launch script
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/ml1301215/llm-alert-analysis.git
cd llm-alert-analysis

# Install dependencies
pip install -r requirements.txt

# Clone LLaMA-Factory into src/
git clone https://github.com/hiyouga/LLaMA-Factory.git src/llamafactory
cd src/llamafactory && pip install -e . && cd ../..
```

## Data Format

Training data follows [alpaca format](https://github.com/tatsu-lab/stanford_alpaca):

```json
{
  "instruction": "你是一个专业的网络安全告警分析专家，基于以下规则判断告警是否需要保留或过滤...",
  "input": "告警信息：\n- 告警ID: ...\n- 告警时间: ...\n- 攻击类型: ...",
  "output": "<alert_id>、<级别>、【<攻击类型>】、<保留/过滤>"
}
```

The training corpus is not included in this repository (proprietary). `data/dataset_info.json` describes the schema for reproducing the setup with your own data.

## Training

```bash
# Stage 1: QLoRA SFT
bash train_fsdp.sh

# Stage 2: Evaluate
llamafactory-cli train configs/qwen3-qlora-eval.yaml

# Merge LoRA weights
llamafactory-cli export configs/merge_qwen3_30b_lora.yaml
```

## Tech Stack

| Component | Detail |
|-----------|--------|
| Base model | Qwen3-30B-A3B (MoE, 3B active params) |
| Fine-tuning | QLoRA (PEFT + bitsandbytes, 4-bit NF4) |
| RL alignment | GRPO (trl) |
| Distribution | FSDP / DeepSpeed Zero2 |
| Framework | LLaMA-Factory |

## Author

Lve Meng (蒙略) — [ml130@mail.ustc.edu.cn](mailto:ml130@mail.ustc.edu.cn) · [GitHub](https://github.com/ml1301215)
