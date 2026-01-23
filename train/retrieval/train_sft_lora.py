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
parser.add_argument("--lr", type=int, default=20, help="Learning rate multiplier")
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

batch = args.batch
rank = args.rank
alpha = args.alpha
epochs = args.epochs
max_steps = args.max_steps
module = args.module
lr = args.lr
learning_rate = lr * 1e-6

data_path = "./data/" + args.data_files + ".jsonl"

data_files = {"train": data_path}

# Load fine-tuning dataset from a JSONL file
split_dataset = load_dataset("json", data_files=data_files)
train_dataset = split_dataset["train"]
print(f"Training set size: {len(train_dataset)}")

if max_steps == 0:
    max_steps = len(train_dataset) * epochs // batch
elif epochs == 0:
    epochs = max_steps * batch / len(train_dataset)

if model_name == "Qwen/Qwen3-4B":
    model_path = "./lora_qwen3_4b/ret-sft-" + str(args.data_files) + "-" + str(module) + "-r" + str(rank) + "-a" + str(alpha) + "-s" + str(max_steps) + "-lr" + str(lr) + "-b" + str(batch)
elif model_name == "Qwen/Qwen3-8B":
    model_path = "./lora_qwen3/ret-sft-" + str(args.data_files) + "-" + str(module) + "-r" + str(rank) + "-a" + str(alpha) + "-s" + str(max_steps) + "-lr" + str(lr) + "-b" + str(batch)
else model_name == "Qwen/Qwen2.5-7B-Instruct":
    model_path = "./lora/ret-sft-" + str(args.data_files) + "-" + str(module) + "-r" + str(rank) + "-a" + str(alpha) + "-s" + str(max_steps) + "-lr" + str(lr) + "-b" + str(batch)

print("Training configurations: batch size:", batch, "rank:", rank, "alpha:", alpha, "epochs:", epochs, "module:", module, "learning rate:", learning_rate)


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

def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

trainable_params = count_trainable_parameters(model)
print(f"Trainable parameters: {trainable_params:,}")
print(f"Trainable parameters: {trainable_params / 1e6:.2f}M")

def preprocess_function(examples):
    
    full_texts = []

    for i in range(len(examples["input"])):
        input_text = examples["input"][i]
        target_text = examples["output_attempt0"][i]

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
    model_name=f"{module}-r{rank}-a{alpha}-s{max_steps}-lr{lr}-b{batch}"
)

# Update the CustomCallback class
class CustomCallback(TrainerCallback):
    def __init__(self, tracker):
        super().__init__()
        self.tracker = tracker

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and 'loss' in logs:
            self.tracker.log_loss(state.global_step, logs['loss'])
            # Plot every 50 steps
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
    # gradient_checkpointing=True,
    warmup_steps=100,
    max_steps=max_steps,
    learning_rate=learning_rate,
    fp16=True,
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
    # eval_dataset=validation_dataset,
    formatting_func=preprocess_function,
    data_collator=collator,
    # peft_config=lora_config,
    callbacks=[CustomCallback(loss_tracker)]
)

# Perform fine-tuning
trainer.train()

model.save_pretrained(model_path)
print("Model saved in the following directory:", model_path)

# After training completes, generate final plot
loss_tracker.plot_loss(f"{result_path}/final_loss_plot.png")
print(f"Loss plot saved to {result_path}/final_loss_plot.png")

input_retrieval = [
    {
        "role": "user",
        "content": f"""Given a problem, provide relevant problems then identify the algorithm behind it and also explain the tutorial of the algorithm.
# Problem:
Problem Description:
Ivan has a robot which is situated on an infinite grid. Initially the robot is standing in the starting cell (0, 0). The robot can process commands. There are four types of commands it can perform:  U — move from the cell (x, y) to (x, y + 1);  D — move from (x, y) to (x, y - 1);  L — move from (x, y) to (x - 1, y);  R — move from (x, y) to (x + 1, y). Ivan entered a sequence of n commands, and the robot processed it. After this sequence the robot ended up in the starting cell (0, 0), but Ivan doubts that the sequence is such that after performing it correctly the robot ends up in the same cell. He thinks that some commands were ignored by robot. To acknowledge whether the robot is severely bugged, he needs to calculate the maximum possible number of commands that were performed correctly. Help Ivan to do the calculations!
Input Specification:
The first line contains one number n — the length of sequence of commands entered by Ivan (1 ≤ n ≤ 100). The second line contains the sequence itself — a string consisting of n characters. Each character can be U, D, L or R.
Output Specification:
Print the maximum possible number of commands from the sequence the robot could perform to end up in the starting cell.
Sample Inputs: ['4\nLDUR', '5\nRRRUU', '6\nLLRRRR']
Sample Outputs: ['4', '0', '4']
Note: None
Take input from: standard input
Give output to: standard output
Time Limit: 2 seconds
Memory Limit: 256 megabytes

Note: If you are writing a function then after the function definition take input from using `input()` function, call the function with specified parameters and finally print the output of the function.

# Exemplars:
Recall three (03) relevant and distinct problems (different from problem mentioned above). For each problem,
1. describe it
2. generate Python3 code step by step to solve that problem
3. finally generate a planning to solve that problem

# Algorithm:

----------------
Important:
Your response must follow the following xml format - (there should be nothing outside the root tag)

<root>
<problem>
# Recall three (03) relevant and distinct problems (different from problem mentioned above). Write each problem in the following format.
<description>
# Describe the problem.
</description>
<code>
# Let's think step by step to solve this problem in Python3 programming language.
</code>
<planning>
# Planning to solve this problem. Make sure the tag is closed properly.
</planning>
</problem>

# similarly add more problems here...

<algorithm>
# Identify the algorithm (Brute-force, Dynamic Programming, Divide-and-conquer, Greedy, Backtracking, Recursive, Binary search, and so on) that needs to be used to solve the original problem.
# Write a useful tutorial about the above mentioned algorithms. Provide a high level generic tutorial for solving this types of problem. Do not generate code.
# Do not add other tags inside the algorithm tag.
</algorithm>
</root>"""
    }
]

device = "cuda" if torch.cuda.is_available() else "cpu"

# Tokenize prompt text
if model_name == "Qwen/Qwen3-8B" or model_name == "Qwen/Qwen3-4B":
    inputs = tokenizer.apply_chat_template(
        input_retrieval,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(device)
else:
    inputs = tokenizer.apply_chat_template(
        input_retrieval,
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