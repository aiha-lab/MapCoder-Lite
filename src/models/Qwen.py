import os
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from .Base import BaseModel
from peft import PeftModel, LoraConfig, get_peft_model
from openai import OpenAI

# Set location of LoRA config file to "/home/woongq/MapCoder-aiha/train/"
train_path = "/home/woongq/MapCoder-aiha/train/"

class QwenBaseModel(BaseModel):
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-32B-Instruct',
        id="Qwen32B",
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        fine_tuned=False,
        model_path=None,
        lora_path=None,
        base_model=None,
    ):
        self.model_name = model_name
        self.id = id
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.fine_tuned = fine_tuned
    
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # If fine-tuned model, load the model with LoRA configuration
        if self.fine_tuned and lora_path and base_model:
            self.lora_path = os.path.join(train_path, lora_path)
            print(f"Loading fine-tuned model: {self.model_name} with LoRA configuration: {lora_path}")
            self.model = base_model.model
            # self.model = PeftModel.from_pretrained(base_model.model, self.lora_path)
            self.model.eval()
            # self.model = PeftModel.from_pretrained(base_model.model, lora_path)
            # self.model.eval()

            # lora_config=LoraConfig.from_pretrained(lora_path)
            # self.model = get_peft_model(base_model, lora_config)
        
        elif model_path:
            model_path = os.path.join(train_path, model_path)
            self.model_path = model_path
            print(f"Loading fine-tuned model: {self.model_name} with model path: {model_path}")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, 
                device_map="auto", 
                torch_dtype=torch.bfloat16
            )
            self.model.eval()

        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, 
                device_map="auto", 
                torch_dtype=torch.bfloat16
            )
            self.model.eval()
        
        # self.model.generation_config.temperature=0.6
        self.model.generation_config.temperature=None
        self.model.generation_config.top_p=None
        self.model.generation_config.top_k=None
                
        # self.model.to(self.device)
    def prompt(self, processed_input: list[dict], with_lora=True):
        # Generate prompt text
        prompt_text = [{"role": processed_input[0]["role"], "content": processed_input[0]["content"]}]       
        # Tokenize prompt text
        model_inputs = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_dict=False,
            return_tensors="pt",
        ).to(self.device)
        # model_inputs = self.tokenizer.apply_chat_template(prompt_text, add_generation_prompt=True)
        if self.fine_tuned and with_lora:
            model = PeftModel.from_pretrained(self.model, self.lora_path, adapter_name="lora")
            # model.set_adapter("lora")
            print(f"Loaded LoRA configuration: {self.lora_path}")
            
            # if self.fine_tuned:
            generated_ids = model.generate(
                input_ids = model_inputs,
                max_new_tokens=self.max_tokens,
                # top_k=self.top_k,
                # top_p=self.top_p,
                do_sample=False,
                max_time=180,
            )

            model.delete_adapter("lora")
        else:
            generated_ids = self.model.generate(
                input_ids = model_inputs,
                max_new_tokens=self.max_tokens,
                # top_k=self.top_k,
                # top_p=self.top_p,
                do_sample=False,
                max_time=180,
            )
        prompt_tokens = model_inputs.size(1)
        generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs, generated_ids)]

        # Decode generated text
        response_text = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        completion_tokens = len(generated_ids[0])
        return response_text, prompt_tokens, completion_tokens

class Qwen32B(QwenBaseModel):
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-32B-Instruct',
        id='Qwen32B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
       )


class Qwen14B(QwenBaseModel):
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-14B-Instruct',
        id='Qwen14B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        fine_tuned=False,
        lora_path=None,
        model_path=None,
        base_model=None,
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=fine_tuned,
            lora_path=lora_path,
            model_path=model_path,
            base_model=base_model,
       )

class Qwen7B(QwenBaseModel):
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        fine_tuned=False,
        lora_path=None,
        model_path=None,
        base_model=None,
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=fine_tuned,
            lora_path=lora_path,
            model_path=model_path,
            base_model=base_model,
       )

########################################################
# Qwen LoRA Fine-tuned
########################################################

class Qwen7BFTRet(Qwen7B): 
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="retrieval/lora/lora-v2-qwen32b-ret-8k-qkvo-r32-s1600",
        # lora_path="retrieval/lora/lora-ret-sft-32b-12k-qkvo-r32-s1000-lr20-b8",
        # lora_path="retrieval/lora/lora-ret-sft-32b-12k-qkvo-r32-s1500-lr20-b16",
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=True,
            lora_path=lora_path,
            base_model=base_model,
        )

class Qwen7BFTPlan(Qwen7B): 
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="planning/lora/lora-plan-sft-32b-mixed-12k-qkvo-r32-s750-lr20-b16",
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=True,
            lora_path=lora_path,
            # lora_path = "planning/lora/lora-plan-sft-32b-mixed-12k-qkvo-r32-s500-lr20-b16",
            # lora_path = "planning/lora/lora-plan-sft-32b-mixed-qkvo-r32-s2000-lr20-b4",
            # lora_path = "planning/./lora/lora-plan-sft-32b-mixed-12k-qkvo-r32-s1000-lr20-b8",
            # lora_path = "planning/lora/lora-plan-sft-32b-gt-4k-qkvo-r32-s500-lr20-b8",
            base_model=base_model,
        )

class Qwen7BFTConf(Qwen7B): 
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        # lora_path="confidence/lora/lora-conf-sft-4k-qkvo-r32-s500",
        lora_path="confidence/lora/lora-v2-32b-conf-8k-qkvo-r32-s1600",
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=True,
            lora_path=lora_path,
            base_model=base_model,
        )

class Qwen7BFTCode(Qwen7B): 
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="coding/lora/lora-code-sft-32b-mixed-12k-qkvo-r32-s100-lr20-b4"
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=True,
            lora_path=lora_path,
            base_model=base_model,
        )

class Qwen7BFTDebug(Qwen7B): 
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="debugging/lora/lora-debug-sft-7k-qkvo-r32-s100-lr20-b4",
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=True,
            lora_path=lora_path,
            base_model=base_model,
        )

########################################################
# Qwen Coder
########################################################

class QwenC7B(QwenBaseModel):
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-Coder-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        fine_tuned=False,
        lora_path=None,
        base_model=None,
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=fine_tuned,
            lora_path=lora_path,
            base_model=base_model,
       )

class QwenC7BFTRet(Qwen7B):
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-Coder-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        fine_tuned=True,
        base_model=None,
        lora_path="retrieval/lora_coder/lora-ret-sft-32b-12k-qkvo-r32-s500-lr20-b4",
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=fine_tuned,
            lora_path=lora_path,
            base_model=base_model,
       )

class QwenC7BFTPlan(Qwen7B):
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-Coder-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        fine_tuned=True,
        base_model=None,
        lora_path="planning/lora_coder/lora-plan-sft-32b-mixed-12k-qkvo-r32-s500-lr20-b4",
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=fine_tuned,
            lora_path=lora_path,
            base_model=base_model,
       )

class QwenC7BFTConf(Qwen7B):
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-Coder-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        fine_tuned=True,
        base_model=None,
        lora_path="confidence/lora_coder/lora-conf-sft-4k-qkvo-r32-s500-lr2e-05-b16",
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=fine_tuned,
            lora_path=lora_path,
            base_model=base_model,
       )

class QwenC7BFTCode(Qwen7B):
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-Coder-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        fine_tuned=True,
        base_model=None,
        lora_path="planning/lora_coder/lora-plan-sft-32b-mixed-12k-qkvo-r32-s500-lr20-b4",
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=fine_tuned,
            lora_path=lora_path,
            base_model=base_model,
       )

class QwenC7BFTDebug(Qwen7B):
    def __init__(
        self,
        model_name='Qwen/Qwen2.5-Coder-7B-Instruct',
        id='Qwen7B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        fine_tuned=True,
        base_model=None,
        lora_path="debugging/lora_coder/debug-sft-all_debug_pass_true_4156-qkvo-r32-s779-lr20-b16",
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=fine_tuned,
            lora_path=lora_path,
            base_model=base_model,
       )

class R1DistillQwen7B(QwenBaseModel):
    def __init__(
        self,
        model_name='deepseek-ai/DeepSeek-R1-Distill-Qwen-7B',
        id='R1DistillQwen7B',
        device=None,
        temperature=0.6,
        top_k=50,
        top_p=0.95,
        max_tokens=131072,
        fine_tuned=False,
        lora_path=None,
        model_path=None,
        base_model=None,
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            fine_tuned=fine_tuned,
            lora_path=lora_path,
            model_path=model_path,
            base_model=base_model,
       )