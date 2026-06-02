#!/bin/bash
# DO NOT use GPTQ/AWQ model in FSDP+QLoRA

YAML_MODEL="configs/qwen3-qlora.yaml"
YAML_FSDP="configs/fsdp_config.yaml"
LM_DIR="src/llamafactory"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch \
    --config_file $YAML_FSDP \
    $LM_DIR/src/train.py $YAML_MODEL



