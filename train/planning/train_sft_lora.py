from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
import torch
import os
from accelerate import PartialState
import argparse
import matplotlib.pyplot as plt
from datetime import datetime
import json

parser = argparse.ArgumentParser(description="Train SFT LoRA model")
parser.add_argument("--batch", type=int, default=8, help="Batch size")
parser.add_argument("--rank", type=int, default=32, help="Rank size")
parser.add_argument("--alpha", type=int, default=32, help="Alpha size")
parser.add_argument("--epochs", type=int, default=0, help="Number of epochs")
parser.add_argument("--max_steps", type=int, default=0, help="Maximum steps")
parser.add_argument("--module", type=str, default="qkvo", choices=["qk", "qkv", "qkvo", "all"], help="Module type")
parser.add_argument("--lr", type=int, default=30, help="Learning rate multiplier")
parser.add_argument("--data_files", type=str, required=True, help="Path to the training data file")
parser.add_argument("--model_name", type=str, required=True, help="Model name")
device_string = PartialState().process_index
args = parser.parse_args()

model_name = args.model_name

model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    device_map={'':device_string}, 
    torch_dtype="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

data_path = "./data/" + args.data_files + ".jsonl"

data_files = {"train": data_path}

split_dataset = load_dataset("json", data_files=data_files)
train_dataset = split_dataset["train"]
print(f"Training set size: {len(train_dataset)}")

batch = args.batch
rank = args.rank
alpha = args.alpha
epochs = args.epochs
max_steps = args.max_steps
module = args.module
lr = args.lr
learning_rate = lr * 1e-6

if max_steps == 0:
    max_steps = len(train_dataset) * epochs // batch
elif epochs == 0:
    epochs = max_steps * batch / len(train_dataset)

print("Training configurations: batch size:", batch, "rank:", rank, "alpha:", alpha, "epochs:", epochs, "module:", module, "learning rate:", learning_rate)

if model_name == "Qwen/Qwen2.5-7B-Instruct":
    model_path = "./lora/plan-sft-" + args.data_files + "-" + str(module) + "-r" + str(rank) + "-a" + str(alpha) + "-s" + str(max_steps) + "-lr" + str(lr) + "-b" + str(batch)
elif model_name == "Qwen/Qwen2.5-Coder-7B-Instruct":
    model_path = "./lora_coder/plan-sft-" + args.data_files + "-" + str(module) + "-r" + str(rank) + "-a" + str(alpha) + "-s" + str(max_steps) + "-lr" + str(lr) + "-b" + str(batch)
elif model_name == "Qwen/Qwen3-8B":
    model_path = "./lora_qwen3/plan-sft-" + args.data_files + "-" + str(module) + "-r" + str(rank) + "-a" + str(alpha) + "-s" + str(max_steps) + "-lr" + str(lr) + "-b" + str(batch)
elif model_name == "Qwen/Qwen3-4B":
    model_path = "./lora_qwen3_4b/plan-sft-" + args.data_files + "-" + str(module) + "-r" + str(rank) + "-a" + str(alpha) + "-s" + str(max_steps) + "-lr" + str(lr) + "-b" + str(batch)
else:
    model_path = "./lora/plan-sft-" + args.data_files + "-" + str(module) + "-r" + str(rank) + "-a" + str(alpha) + "-s" + str(max_steps) + "-lr" + str(lr) + "-b" + str(batch)
if module == "qk":
    target_modules = ["self_attn.q_proj", "self_attn.k_proj"]
elif module == "qkv":
    target_modules = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
elif module == "qkvo":
    target_modules = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
elif module == "all":
    target_modules = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

# Set up LoRA configuration parameters
lora_config = LoraConfig(
    r=rank,
    lora_alpha=alpha,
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

        # 만약 input_text가 문자열이면 메시지 리스트로 변환하고,
        # 이미 리스트 또는 딕셔너리라면 그대로 사용
        if isinstance(input_text, str):
            messages = [{"role": "user", "content": input_text}]
        elif isinstance(input_text, dict):
            messages = [input_text]
        elif isinstance(input_text, list):
            messages = input_text
        else:
            continue  # 알 수 없는 형식이므로 건너뜀

        if model_name == "Qwen/Qwen3-8B" or model_name == "Qwen/Qwen3-4B":
            input_template = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                return_dict=False,
                enable_thinking=False,
            )
        else:
            input_template = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                return_dict=False,
            )

        output_template = target_text + "<|im_end|>"

        full_text = input_template + output_template

        output_ids = tokenizer(full_text, truncation=False, return_tensors="pt")["input_ids"]
        # if the length of the input_ids exceeds 4096, then skip this example
        if output_ids.shape[1] > 8192:
            continue 

        full_texts.append(full_text)

    return full_texts

if model_name == "Qwen/Qwen3-4B":
    result_path = "./results_qwen3_4b/" + model_path
elif model_name == "Qwen/Qwen3-8B":
    result_path = "./results_qwen3/" + model_path
elif model_name == "Qwen/Qwen2.5-7B-Instruct":
    result_path = "./results/" + model_path
else:
    result_path = "./results/" + model_path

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
        
        # Save to JSON file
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
    model_name=f"{module}-r{rank}-a{alpha}-e{epochs}-lr{lr}-b{batch}"
)

# Update the CustomCallback class
class CustomCallback(TrainerCallback):
    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and 'loss' in logs:
            self.tracker.log_loss(state.global_step, logs['loss'])
            # Plot every 10 steps
            if state.global_step % 10 == 0:
                self.tracker.plot_loss(f"{result_path}/loss_plot.png")

    # Add required empty methods
    def on_init_end(self, args, state, control, **kwargs):
        pass

# Configure training arguments
training_args = SFTConfig(
    output_dir=result_path,
    max_seq_length=8192,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=batch,
    warmup_steps=100,
    max_steps=max_steps,
    learning_rate=learning_rate,
    bf16=True,
    logging_steps=1,
    logging_dir="./logs",
    save_strategy="no",
    # save_strategy="steps",
    # save_steps=50,
    # save_total_limit=2,
)

if model_name == "Qwen/Qwen3-8B" or model_name == "Qwen/Qwen3-4B":
    response_template = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
else:
    response_template = "<|im_start|>assistant\n"
collator = DataCollatorForCompletionOnlyLM(response_template=response_template, tokenizer=tokenizer)

# Set up the Trainer
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    formatting_func=preprocess_function,
    data_collator=collator,
    callbacks=[CustomCallback(loss_tracker)]
)

# Perform fine-tuning
trainer.train()

model.save_pretrained(model_path)
print("Model saved in the following directory:", model_path)

# After training completes, generate final plot
loss_tracker.plot_loss(f"{result_path}/final_loss_plot.png")
print(f"Loss plot saved to {result_path}/final_loss_plot.png")

input_for_problem_planning = [
    {
        "role": "user",
        "content": f"""Given a competitive programming problem generate a concrete planning to solve the problem.
# Problem:

Problem 1: Even Sum Pair
Given an array of integers, determine if there exists a pair of numbers in the array such that their sum is even.

# Planning:

1. Read the input array.
2. Initialize a flag to keep track of whether a valid pair is found.
3. Use nested loops to check all possible pairs in the array.
4. If a pair with an even sum is found, set the flag to True and break out of the loops.
5. Print "YES" if the flag is True, otherwise print "NO".

## Relevant Algorithm to solve the next problem:

The algorithm used to solve the original problem is a **Brute-force** approach. 

### Tutorial on Brute-force Algorithm:
A brute-force algorithm is a straightforward method of solving a problem by trying all possible solutions until the correct one is found. It is often used when the problem size is small, and the solution space is manageable.

#### Steps to Apply Brute-force:
1. **Identify the Problem Space**: Determine all possible solutions or combinations that need to be checked.
2. **Generate All Possible Solutions**: Enumerate all possible solutions within the problem space.
3. **Evaluate Each Solution**: Check each solution against the problem's constraints or requirements.
4. **Select the Correct Solution**: Once a solution that satisfies the problem's conditions is found, return it.

#### Advantages:
- **Simplicity**: Brute-force algorithms are easy to understand and implement.
- **Guaranteed Solution**: If a solution exists, a brute-force approach will find it.

#### Disadvantages:
- **Inefficiency**: For large problem sizes, brute-force algorithms can be very slow due to the large number of possible solutions.
- **Resource Intensive**: They may require significant computational resources, especially for problems with exponential complexity.

#### When to Use:
- When the problem size is small.
- When the solution space is limited.
- When a quick and simple solution is needed, and efficiency is not a primary concern.

In the context of the original problem, the brute-force approach involves checking all possible ways to divide the watermelon into two parts and verifying if both parts have an even weight. This is feasible because the weight constraint (1 ≤ w ≤ 100) is small, making the brute-force approach efficient enough.

## Problem to be solved:
Problem Description:
One hot summer day Pete and his friend Billy decided to buy a watermelon. They chose the biggest and the ripest one, in their opinion. After that the watermelon was weighed, and the scales showed w kilos. They rushed home, dying of thirst, and decided to divide the berry, however they faced a hard problem.Pete and Billy are great fans of even numbers, that's why they want to divide the watermelon in such a way that each of the two parts weighs even number of kilos, at the same time it is not obligatory that the parts are equal. The boys are extremely tired and want to start their meal as soon as possible, that's why you should help them and find out, if they can divide the watermelon in the way they want. For sure, each of them should get a part of positive weight.
Input Specification:
The first (and the only) input line contains integer number w (1 ≤ w ≤ 100) — the weight of the watermelon bought by the boys.
Output Specification:
Print YES, if the boys can divide the watermelon into two parts, each of them weighing even number of kilos; and NO in the opposite case.
Sample Inputs: ['8']
Sample Outputs: ['YES']
Note: NoteFor example, the boys can divide the watermelon into two parts of 2 and 6 kilos respectively (another variant — two parts of 4 and 4 kilos).
Take input from: standard input
Give output to: standard output
Time Limit: 1 second
Memory Limit: 64 megabytes

Note: If you are writing a function then after the function definition take input from using `input()` function, call the function with specified parameters and finally print the output of the function.
## Sample Test cases: 
Input:
8
Expected output:
YES

## Planning:

----------------
Important: You should give only the planning to solve the problem. Do not add extra explanation or words."""
    }
]

device = "cuda" if torch.cuda.is_available() else "cpu"

# Tokenize prompt text
if model_name == "Qwen/Qwen3-4B" or model_name == "Qwen/Qwen3-8B":
    inputs = tokenizer.apply_chat_template(
        input_for_problem_planning,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(device)
else:
    inputs = tokenizer.apply_chat_template(
        input_for_problem_planning,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=4096,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

# Decode the generated output
generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, outputs)]
response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

print("\n\n________________________")
print("Response from our problem planning: ")
print(response, flush=True)