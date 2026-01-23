import sys
from datetime import datetime
from constants.paths import *

from models.Gemini import Gemini
# from models.OpenAI import OpenAIModel

from results.Results import Results

from promptings.PromptingFactory import PromptingFactory
from Datasets.DatasetFactory import DatasetFactory
from models.ModelFactory import ModelFactory

import argparse

parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset", 
    type=str, 
    default="HumanEval", 
    choices=[
        "HumanEval", 
        "MBPP", 
        "APPS",
        "APPSTrain",
        "APPSSmall",
        "xCodeEval",
        "xCodeEvalEasy",
        "xCodeEvalSmall", 
        "xCodeTrain",
        "CC",
        "CCSmall",
        "CCTrain",
    ]
)
parser.add_argument(
    "--strategy", 
    type=str, 
    default="MapCoder", 
    choices=[
        "Direct",
        "CoT",
        "SelfPlanning",
        "Analogical",
        "MapCoder",
        "MapCoderRPC",
        "RPC_Supervisor",
    ]
)

parser.add_argument(
    "--ret", 
    type=str, 
    default="None", 
    choices=[
        "ChatGPT",
        "GPT4",
        "Gemini",
        "Mistral",
        "Qwen32B",
        "Qwen14B",
        "Qwen7B",
        "QwenC7B",
        "QwenC7BFTRet",
        "Qwen7BFTRet",
        "Llama8B",
        "Llama8BFTRet",
        "CLlama7B",
        "CLlama7BFTRet",
        "DeepSeekV3",
        "VLLM_Qwen32B",
        "VLLM_Qwen14B",
        "VLLM_Qwen7B",
        "VLLM_Qwen3_8B",
        "VLLM_Qwen3_32B",
    ]
)
parser.add_argument(
    "--plan", 
    type=str, 
    default="None", 
    choices=[
        "ChatGPT",
        "GPT4",
        "Gemini",
        "Mistral",
        "Qwen32B",
        "Qwen7B",
        "Qwen7BFTPlan",
        "QwenC7B",
        "QwenC7BFTPlan",
        "Qwen14B",
        "Llama8B",
        "Llama8BFTPlan",
        "DeepSeekV3",
        "VLLM_Qwen32B",
        "VLLM_Qwen14B",
        "VLLM_Qwen7B",
        "CLlama7B",
        "CLlama7BFTPlan",
        "VLLM_Qwen3_8B",
        "VLLM_Qwen3_32B",
    ]
)

parser.add_argument(
    "--conf", 
    type=str, 
    default="None", 
    choices=[
        "ChatGPT",
        "GPT4",
        "Gemini",
        "Mistral",
        "Qwen32B",
        "Qwen7B",
        "Qwen14B",
        "Qwen7BFTConf",
        "Qwen7BFTPlan",
        "QwenC7B",
        "QwenC7BFTConf",
        "Llama8B",
        "Llama8BFTConf",
        "CLlama7B",
        "CLlama7BFTConf",
        "DeepSeekV3",
        "VLLM_Qwen32B",
        "VLLM_Qwen14B",
        "VLLM_Qwen7B",
        "VLLM_Qwen3_8B",
        "VLLM_Qwen3_32B",
    ]
)

parser.add_argument(
    "--code", 
    type=str, 
    default="ChatGPT", 
    choices=[
        "ChatGPT",
        "GPT4",
        "Gemini",
        "Mistral",
        "Qwen32B",
        "Qwen7B",
        "Qwen14B",
        "Qwen7BFTCode",
        "R1DistillQwen7B",
        "QwenC7B",
        "QwenC7BFTCode",
        "Llama8B",
        "Llama8BFTCode",
        "CLlama7B",
        "CLlama7BFTCode",
        "DeepSeekV3",
        "VLLM_Qwen32B",
        "VLLM_Qwen14B",
        "VLLM_Qwen7B",
        "VLLM_Qwen3_8B",
        "VLLM_Qwen3_32B",
    ],
    help="Model to use for the strategy or coding for MapCoder"
)
parser.add_argument(
    "--debug", 
    type=str, 
    default="None", 
    choices=[
        "ChatGPT",
        "GPT4",
        "Gemini",
        "Mistral",
        "Qwen32B",
        "Qwen7B",
        "Qwen14B",
        "Qwen7BDebug",
        "Qwen7BFTDebug",
        "QwenC7B",
        "QwenC7BFTDebug",
        "Llama8B",
        "Llama8BFTDebug",
        "CLlama7B",
        "CLlama7BFTDebug",
        "DeepSeekV3",
        "VLLM_Qwen32B",
        "VLLM_Qwen14B",
        "VLLM_Qwen7B",
        "R1DistillQwen7B",
        "VLLM_Qwen3_8B",
        "VLLM_Qwen3_32B",
    ]
)

parser.add_argument(
    "--lora_path_ret",
    type=str,
    default=None
)

parser.add_argument(
    "--lora_path_plan",
    type=str,
    default=None
)

parser.add_argument(
    "--lora_path_code",
    type=str,
    default=None
)

parser.add_argument(
    "--lora_path_debug",
    type=str,
    default=None
)

parser.add_argument(
    "--lora_path_map",
    type=str,
    default=None
)

parser.add_argument(
    "--temperature", 
    type=float, 
    default=0
)
parser.add_argument(
    "--pass_at_k", 
    type=int, 
    default=1
)
parser.add_argument(
    "--language", 
    type=str, 
    default="Python3", 
    choices=[
        "C",
        "C#",
        "C++",
        "Go",
        "PHP",
        "Python3",
        "Ruby",
        "Rust",
    ]
)
parser.add_argument(
    "--track", 
    type=str, 
    default=None
)

parser.add_argument(
    "--postfix",
    type=str,
    default=None
)

parser.add_argument(
    "--t",
    type=int,
    default=5
)

args = parser.parse_args()

DATASET = args.dataset
STRATEGY = args.strategy
RET = args.ret
PLAN = args.plan
CONF = args.conf
CODE = args.code
DEBUG = args.debug
TEMPERATURE = args.temperature
PASS_AT_K = args.pass_at_k
LANGUAGE = args.language
TRACK = args.track
t = args.t

agents = []

if STRATEGY == "MapCoder" or STRATEGY == "MapCoderRPC" or STRATEGY == "RPC_Supervisor":
    RUN_NAME = f"{RET}-{PLAN}-{CONF}-{CODE}-{DEBUG}-{STRATEGY}-{DATASET}-{LANGUAGE}-{TEMPERATURE}-{PASS_AT_K}"
    agent_models = [RET, PLAN, CONF, CODE, DEBUG]
    unique_models = set(agent_models) # remove duplicates

    base_models = {}
    fine_tuned_models = {}

    # Separate base models from fine-tuned models
    for model in unique_models:
        if "FT" in model:
            base_name = model.split("FT")[0]
            fine_tuned_models[model] = base_name
            # Check if base model is already in base_models
            if base_name not in base_models:
                base_models[base_name] = base_name
        elif model != "None":
            base_models[model] = model

    # Load base models
    # Load Qwen32B first if present
    if "Qwen32B" in base_models:
        print(f"Loading base model: Qwen32B")
        base_models["Qwen32B"] = ModelFactory.get_model_class("Qwen32B")(temperature=TEMPERATURE)
        
    # Load remaining base models
    for base_model_name in base_models.keys():
        if base_model_name != "Qwen32B":
            print(f"Loading base model: {base_model_name}")
            base_models[base_model_name] = ModelFactory.get_model_class(base_model_name)(temperature=TEMPERATURE)

    model_instaces = {}
    for model, base_name in fine_tuned_models.items():
        if base_name in base_models:
            print(f"Loading fine-tuned model: {model} with base model: {base_name}")
            if "Ret" in model:
                model_instaces[model] = ModelFactory.get_model_class(model)(temperature=TEMPERATURE, base_model=base_models[base_name], lora_path=args.lora_path_ret)
            elif "Plan" in model:
                model_instaces[model] = ModelFactory.get_model_class(model)(temperature=TEMPERATURE, base_model=base_models[base_name], lora_path=args.lora_path_plan)
            elif "Code" in model:
                model_instaces[model] = ModelFactory.get_model_class(model)(temperature=TEMPERATURE, base_model=base_models[base_name], lora_path=args.lora_path_code)
            elif "Debug" in model:
                model_instaces[model] = ModelFactory.get_model_class(model)(temperature=TEMPERATURE, base_model=base_models[base_name], lora_path=args.lora_path_debug)
            elif "Map" in model:
                model_instaces[model] = ModelFactory.get_model_class(model)(temperature=TEMPERATURE, base_model=base_models[base_name], lora_path=args.lora_path_map)
            else:
                model_instaces[model] = ModelFactory.get_model_class(model)(temperature=TEMPERATURE, base_model=base_models[base_name])
        else:
            print(f"Loading base model: {base_name}")
            base_model = ModelFactory.get_model_class(base_name)(temperature=TEMPERATURE)
            print(f"Loading fine-tuned model: {model} with base model: {base_name}")
            model_instaces[model] = ModelFactory.get_model_class(model)(temperature=TEMPERATURE, base_model=base_model)

    for base_model_name, instance in base_models.items():
        model_instaces[base_model_name] = instance

    for model_name in agent_models:
        if model_name in model_instaces:
            agents.append(model_instaces[model_name])
        else:
            agents.append(None)

else:
    RUN_NAME = f"{CODE}-{STRATEGY}-{DATASET}-{LANGUAGE}-{TEMPERATURE}-{PASS_AT_K}"
    # Model initialization
    agents.append(ModelFactory.get_model_class(CODE)(temperature=TEMPERATURE))

## yymmdd-HHMMSS
if args.postfix is not None:
    postfix = args.postfix
else:
    postfix = datetime.now().strftime("%y%m%d-%H%M%S")
# postfix = '250120-012656'
RESULTS_PATH = f"./outputs/{STRATEGY}/{DATASET}/{RUN_NAME}-{postfix}.jsonl"

start_time = datetime.now()
print(f"#########################\nRunning start {RUN_NAME}, Time: {datetime.now()}\n##########################\n")

if DATASET == "APPSTrain":
    import sys
    sys.set_int_max_str_digits(10000)  # Set to a value higher than 9131

if STRATEGY == "MapCoder" or STRATEGY == "MapCoderRPC" or STRATEGY == "RPC_Supervisor":
    print(f"Agents: {agents}")
    strategy = PromptingFactory.get_prompting_class(STRATEGY)(
        retrieval=agents[0],
        planning=agents[1],
        confidence=agents[2],
        coding=agents[3],
        debugging=agents[4],
        data=DatasetFactory.get_dataset_class(DATASET)(),
        language=LANGUAGE,
        pass_at_k=PASS_AT_K,
        results=Results(RESULTS_PATH),
        track=TRACK,
        t=t
    )
else:
    strategy = PromptingFactory.get_prompting_class(STRATEGY)(
        retrieval=agents[0],
        planning=agents[0],
        confidence=agents[0],
        coding=agents[0],
        debugging=agents[0],
        data=DatasetFactory.get_dataset_class(DATASET)(),
        language=LANGUAGE,
        pass_at_k=PASS_AT_K,
        results=Results(RESULTS_PATH),
        t=t
    )

strategy.run()

end_time = datetime.now()
print(f"#########################\nRunning end {RUN_NAME}, Time: {datetime.now()}, Total time taken: {end_time - start_time}\n##########################\n")