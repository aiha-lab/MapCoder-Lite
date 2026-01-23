#!/bin/bash

GPU_ID=$1

epochs=(   3  )
batches=(  64  )
lrs=(      20  )
data_files=( planning_train )

num_configs=${#epochs[@]}
for ((i=0; i<num_configs; i++)); do
    echo "Running configuration $((i+1))/$num_configs:"
    echo "  epochs=${epochs[i]}"
    echo "  batch_size=${batches[i]}"
    echo "  learning_rate=${lrs[i]}"
    echo "  on GPU $GPU_ID"
    
    CUDA_VISIBLE_DEVICES="$GPU_ID" python train_sft_lora.py \
        --batch "${batches[i]}" \
        --rank 32 \
        --alpha 32 \
        --epochs "${epochs[i]}" \
        --module qkvo \
        --lr "${lrs[i]}" \
        --data_files "${data_files[i]}" \
        --model_name Qwen/Qwen2.5-7B-Instruct

    sleep 5
done