# llm-alert-analysis

Two-stage fine-tuning of Qwen3-30B-A3B for binary security alert triage: retain (高危) or filter (低危). Built at Chengting Technology / Vulfocus (2025.10–2025.12). Final accuracy: >90% on held-out evaluation set. Deployed to production.

## Training pipeline

```
Qwen3-30B-A3B (base)
    │
    ▼  QLoRA SFT  (4-bit NF4, r=64, α=128, FSDP across 8× A100)
SFT checkpoint
    │
    ▼  GRPO  (group-relative policy optimization, no value network)
Production model
```

Stage 1 uses supervised fine-tuning on labeled alert data. Stage 2 uses GRPO to improve decision boundary sharpness without a separate reward model.

## Requirements

- Linux 64-bit, Python 3.12.3, CUDA 12.0
- 8× A100/H100 (≥24GB VRAM each)
- LLaMA-Factory

## Setup

```bash
git clone https://github.com/ml1301215/llm-alert-analysis.git
cd llm-alert-analysis
pip install -r requirements.txt
git clone https://github.com/hiyouga/LLaMA-Factory.git src/llamafactory
cd src/llamafactory && pip install -e . && cd ../..
```

## Data format

Alpaca format. Training corpus is proprietary and not included. `data/dataset_info.json` describes the schema for reproducing with your own data.

```json
{
  "instruction": "你是一个专业的网络安全告警分析专家，基于以下规则判断告警是否需要保留或过滤...",
  "input": "告警信息：\n- 告警ID: ...\n- 告警时间: ...\n- 攻击类型: ...",
  "output": "<alert_id>、<级别>、【<攻击类型>】、<保留/过滤>"
}
```

## Training

```bash
# Stage 1: QLoRA SFT
bash train_fsdp.sh

# Evaluate
llamafactory-cli train configs/qwen3-qlora-eval.yaml

# Merge LoRA weights
llamafactory-cli export configs/merge_qwen3_30b_lora.yaml
```

## Config files

```
configs/
├── qwen3-qlora.yaml          # Main SFT config
├── fsdp_config.yaml          # FSDP distributed training
├── deepspeed_zero2.yaml      # DeepSpeed Zero2 alternative
├── qwen3-qlora-eval.yaml     # Evaluate fine-tuned model
├── qwen3-eval.yaml           # Evaluate base model
├── merge_qwen3_30b_lora.yaml # Merge LoRA weights
└── qwen3-merged-eval.yaml    # Evaluate merged model
```

## Author

Lve Meng — [ml130@mail.ustc.edu.cn](mailto:ml130@mail.ustc.edu.cn)
