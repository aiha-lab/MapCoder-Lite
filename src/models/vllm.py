import pprint
import os
import dotenv
import time

from .Base import BaseModel
from openai import OpenAI
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer

dotenv.load_dotenv()

# Set location of LoRA config file to "/home/woongq/MapCoder-aiha/train/"
train_path = "/home/woongq/MapCoder-aiha/train/"

class VLLM(BaseModel):
    def __init__(
        self,
        model_name="Qwen/Qwen2.5-32B-Instruct",
        temperature=0,
        lora_path=None,
        fine_tuned=False,
        base_model=None,
    ):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # self.client = OpenAI(
        #     base_url="http://localhost:8000/v1",
        # )
        if fine_tuned and lora_path and base_model:
            # self.model = LLM(model=self.model_name, max_model_len=8192, enable_lora=True)
            self.model = base_model.model
            self.lora_path = os.path.join(train_path, lora_path)
        else:
            self.model = LLM(model=self.model_name, max_model_len=8192, enable_lora=True, max_lora_rank=32)
            
        self.temperature = temperature
        self.fine_tuned = fine_tuned
        
    # def prompt(self, processed_input, **kwargs):
    #     completion = self.client.chat.completions.create(
    #         model=self.model_name,
    #         messages=processed_input,
    #         temperature=self.temperature,
    #     )
        
    #     return completion.choices[0].message.content, completion.usage.prompt_tokens, completion.usage.completion_tokens
    
    def prompt(self, processed_input, **kwargs):
        sampling_params = SamplingParams(temperature=self.temperature, max_tokens=8192)
        if self.fine_tuned:
            print(f"Loaded LoRA configuration: {self.lora_path}")
            outputs = self.model.chat(
                processed_input, 
                sampling_params, 
                use_tqdm=False, 
                lora_request=LoRARequest("lora", 1, self.lora_path)
            )
        else:
            # if model is Qwen3, disable thinking
            if self.model_name == "Qwen/Qwen3-8B" or self.model_name == "Qwen/Qwen3-32B":
                outputs = self.model.chat(
                    processed_input, 
                    sampling_params, 
                    use_tqdm=False,
                    chat_template_kwargs={"enable_thinking": False}
                )
            else:
                outputs = self.model.chat(
                    processed_input, 
                    sampling_params, 
                    use_tqdm=False
                )
        return outputs[0].outputs[0].text, len(outputs[0].prompt_token_ids), len(outputs[0].outputs[0].token_ids)

class VLLM_Qwen32B(VLLM):
    def __init__(
        self, 
        model_name="Qwen/Qwen2.5-32B-Instruct",
        temperature=0, 
        lora_path=None,
        fine_tuned=False,
        base_model=None,
    ):
        super().__init__(model_name=model_name, temperature=temperature, lora_path=lora_path, fine_tuned=fine_tuned, base_model=base_model)
        
class VLLM_Qwen14B(VLLM):
    def __init__(
        self, 
        model_name="Qwen/Qwen2.5-14B-Instruct",
        temperature=0, 
        lora_path=None,
        fine_tuned=False,
        base_model=None,
    ):
        super().__init__(model_name=model_name, temperature=temperature, lora_path=lora_path, fine_tuned=fine_tuned, base_model=base_model)

class VLLM_Qwen7B(VLLM):
    def __init__(
        self, 
        model_name="Qwen/Qwen2.5-7B-Instruct",
        temperature=0, 
        lora_path=None,
        fine_tuned=False,
        base_model=None,
    ):
        super().__init__(model_name=model_name, temperature=temperature, lora_path=lora_path, fine_tuned=fine_tuned, base_model=base_model)

########################################################
# Qwen3
########################################################

class VLLM_Qwen3_8B(VLLM):
    def __init__(
        self, 
        model_name="Qwen/Qwen3-8B",
        temperature=0, 
        lora_path=None,
        fine_tuned=False,
        base_model=None,
    ):
        super().__init__(model_name=model_name, temperature=temperature, lora_path=lora_path, fine_tuned=fine_tuned, base_model=base_model)

class VLLM_Qwen3_32B(VLLM):
    def __init__(
        self, 
        model_name="Qwen/Qwen3-32B",
        temperature=0, 
        lora_path=None,
        fine_tuned=False,
        base_model=None,
    ):
        super().__init__(model_name=model_name, temperature=temperature, lora_path=lora_path, fine_tuned=fine_tuned, base_model=base_model)