from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
import torch
import os
from accelerate import PartialState
import matplotlib.pyplot as plt
from datetime import datetime
import json
device_string = PartialState().process_index

model_name = "Qwen/Qwen2.5-7B-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    device_map={'':device_string}, 
    torch_dtype="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
if tokenizer.pad_token is None:
    if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    else:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        model.resize_token_embeddings(len(tokenizer))
        model.config.pad_token_id = tokenizer.pad_token_id

rank = 32
max_steps = 500
module = "qkvo"
lr = 2e-5
batch = 16

if module == "qk":
    target_modules = ["self_attn.q_proj", "self_attn.k_proj"]
elif module == "qkv":
    target_modules = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
elif module == "qkvo":
    target_modules = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
elif module == "all":
    target_modules = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

# model_path = "./lora_llama/lora-conf-sft-4k-" + str(module) + "-r" + str(rank) + "-s" + str(max_steps)
if model_name == "Qwen/Qwen2.5-7B-Instruct":
    model_path = "./lora/lora-conf-sft-4k-" + str(module) + "-r" + str(rank) + "-s" + str(max_steps) + "-lr" + str(lr) + "-b" + str(batch)
elif model_name == "codellama/CodeLlama-7b-Instruct-hf":
    model_path = "./lora_codellama/lora-conf-sft-4k-" + str(module) + "-r" + str(rank) + "-s" + str(max_steps) + "-lr" + str(lr) + "-b" + str(batch)

# Set up LoRA configuration parameters
lora_config = LoraConfig(
    r=rank,
    lora_alpha=rank,
    target_modules=target_modules,
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
    
def preprocess_function(examples):
    
    full_texts = []
    for i in range(len(examples["input"])):
        input_text = examples["input"][i]
        target_text = examples["output"][i]
        

        if isinstance(input_text, str):
            messages = [{"role": "user", "content": input_text}]
        elif isinstance(input_text, dict):
            messages = [input_text]
        elif isinstance(input_text, list):
            messages = input_text
        else:
            continue

        input_template = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            return_dict=False,
        )

        if model_name == "meta-llama/Llama-3.1-8B-Instruct":
            output_template = target_text + "<|eot_id|>"
        elif model_name == "codellama/CodeLlama-7b-Instruct-hf":
            output_template = target_text + "</s>"
        elif model_name == "Qwen/Qwen2.5-Coder-7B-Instruct":
            output_template = target_text + "<|im_end|>"

        full_text = input_template + output_template

        output_ids = tokenizer(full_text, truncation=False, return_tensors="pt")["input_ids"]
        # if the length of the input_ids exceeds 4096, then skip this example
        if output_ids.shape[1] > 4096:
            continue 

        full_texts.append(full_text)

    return full_texts

# Load fine-tuning dataset from a JSONL file
data_files = {"train": "./data/confidence_32b_4500.jsonl"}
split_dataset = load_dataset("json", data_files=data_files)

# Split the dataset into training and validation sets
split_ratio = 0.1  # Percentage of data for validation (e.g., 10%)
train_valid_split = split_dataset["train"].train_test_split(test_size=split_ratio)

# Assign training and validation datasets
train_dataset = train_valid_split["train"]
validation_dataset = train_valid_split["test"]

# Confirm the split
print(f"Training set size: {len(train_dataset)}")
print(f"Validation set size: {len(validation_dataset)}")

result_path = "./results/" + model_path

# Configure training arguments
training_args = SFTConfig(
    output_dir=result_path,
    max_seq_length=4096,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=batch,
    warmup_steps=100,
    max_steps=max_steps,
    learning_rate=lr,
    fp16=True,
    logging_steps=10,
    logging_dir="./logs",
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
)

# response_template = "<|im_start|>assistant\n"
if model_name == "meta-llama/Llama-3.1-8B-Instruct":
    response_template = "<|start_header_id|>assistant<|end_header_id|>\n\n"
elif model_name == "Qwen/Qwen2.5-7B-Instruct":
    response_template = "<|im_start|>assistant\n"

collator = DataCollatorForCompletionOnlyLM(response_template=response_template, tokenizer=tokenizer)

# Add this class before trainer initialization
class LossTracker:
    def __init__(self, log_dir, model_name):
        self.losses = []
        self.steps = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = f"{log_dir}/training_loss_{timestamp}.json"
        self.model_name = model_name

    def log_loss(self, step, loss):
        self.steps.append(step)
        self.losses.append(loss)
        
        with open(self.log_file, 'w') as f:
            json.dump({'steps': self.steps, 'losses': self.losses}, f)

    def plot_loss(self, save_path):
        plt.figure(figsize=(10, 6))
        plt.plot(self.steps, self.losses)
        plt.title(f'Training Loss - {self.model_name}')
        plt.xlabel('Step')
        plt.ylabel('Loss')
        plt.grid(True)
        plt.savefig(save_path)
        plt.close()

# Create loss tracker instance before trainer initialization
loss_tracker = LossTracker(
    log_dir=result_path,
    model_name=f"{module}-r{rank}-s{max_steps}-lr{lr}-b{batch}"
)

# Update the CustomCallback class
class CustomCallback(TrainerCallback):
    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and 'loss' in logs:
            self.tracker.log_loss(state.global_step, logs['loss'])
            if state.global_step % 10 == 0:
                self.tracker.plot_loss(f"{result_path}/loss_plot.png")

    def on_init_end(self, args, state, control, **kwargs):
        pass

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    formatting_func=preprocess_function,
    data_collator=collator,
    callbacks=[CustomCallback(loss_tracker)]
)

trainer.train()

model.save_pretrained(model_path)
print("Model saved in the following directory:", model_path)