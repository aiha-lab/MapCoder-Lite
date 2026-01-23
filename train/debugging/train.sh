#!/bin/bash


GPU_ID=$1
echo "Running on GPU $GPU_ID"

epochs=(1)
batches=(  16   )
lrs=(      20  )
rank=(    32  )
modules=(   qkvo  )

num_configs=${#epochs[@]}

for ((i=0; i<num_configs; i++)); do
    echo "Running configuration $((i+1))/$num_configs:"
    echo "  epochs=${epochs[i]}"
    echo "  batch_size=${batches[i]}"
    echo "  learning_rate=${lrs[i]}"
    echo "  rank=${rank[i]}"
    echo "  module=${modules[i]}"
    echo "  on GPU $GPU_ID"
    
    CUDA_VISIBLE_DEVICES="$GPU_ID" python train_sft_lora.py \
        --batch "${batches[i]}" \
        --rank "${rank[i]}" \
        --epochs "${epochs[i]}" \
        --module "${modules[i]}" \
        --lr "${lrs[i]}" \
        --data_files debugging_train \
        --model_name Qwen/Qwen2.5-7B-Instruct
        
    sleep 5
done
