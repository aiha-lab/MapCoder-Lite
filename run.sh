#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python src/main.py \
    --ret Qwen7BFTRet \
    --lora_path_ret retrieval/lora/ret-sft-merged_true-qkvo-r32-s427-lr20-b16 \
    --plan Qwen7BFTPlan \
    --lora_path_plan planning/lora/plan-sft-verify_7b-qkvo-r32-s211-lr20-b16 \
    --conf Qwen7BFTConf \
    --code Qwen7BFTCode \
    --lora_path_code coding/lora/code-sft-verify_7b_coding-qkvo-r32-s211-lr20-b16 \
    --debug Qwen7BFTDebug \
    --lora_path_debug debugging/lora/debug-sft-all_true_4156-qkvo-r32-s779-lr20-b16 \
    --dataset xCodeEval \
    --strategy MapCoder