import os
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
from .Base import BaseModel
from peft import PeftModel, LoraConfig, get_peft_model

# Set location of LoRA config file to "/home/woongq/MapCoder-aiha/train/"
train_path = "/home/woongq/MapCoder-aiha/train/"

class LlamaBaseModel(BaseModel):
    def __init__(
        self,
        model_name='meta-llama/Llama-3.1-8B-Instruct',
        id="Llama8B",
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
            self.model.eval()
        
        elif model_path:
            model_path = os.path.join(train_path, model_path)
            self.model_path = model_path
            print(f"Loading fine-tuned model: {self.model_name} with model path: {model_path}")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path, 
                device_map="auto", 
                torch_dtype="auto"
            )
            self.model.eval()

        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, 
                device_map="auto", 
                torch_dtype="auto"
            )
            self.model.eval()
        
        self.model.generation_config.temperature=None
        self.model.generation_config.top_p=None
        self.model.generation_config.top_k=None
                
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
        if self.fine_tuned and with_lora:
            model = PeftModel.from_pretrained(self.model, self.lora_path, adapter_name="lora")
            print(f"Loaded LoRA configuration: {self.lora_path}")
            
            generated_ids = model.generate(
                input_ids = model_inputs,
                max_new_tokens=self.max_tokens,
                do_sample=False,
                max_time=180,
            )

            model.delete_adapter("lora")
        else:
            generated_ids = self.model.generate(
                input_ids = model_inputs,
                max_new_tokens=self.max_tokens,
                do_sample=False,
                max_time=180,
            )
        prompt_tokens = model_inputs.size(1)
        generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs, generated_ids)]

        # Decode generated text
        response_text = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        completion_tokens = len(generated_ids[0])
        return response_text, prompt_tokens, completion_tokens

class Llama8B(LlamaBaseModel):
    def __init__(
        self,
        model_name='meta-llama/Llama-3.1-8B-Instruct',
        id='Llama8B',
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
        

class Llama8BFTRet(Llama8B): 
    def __init__(
        self,
        model_name='meta-llama/Llama-3.1-8B-Instruct',
        id='Llama8B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="retrieval/lora_llama/ret-sft-merged_ret_true-qkvo-r32-s427-lr20-b16",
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

class Llama8BFTPlan(Llama8B): 
    def __init__(
        self,
        model_name='meta-llama/Llama-3.1-8B-Instruct',
        id='Llama8B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="planning/lora_llama/plan-sft-verify_7b_planning_1126-qkvo-r32-s211-lr20-b16",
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

class Llama8BFTConf(Llama8B): 
    def __init__(
        self,
        model_name='meta-llama/Llama-3.1-8B-Instruct',
        id='Llama8B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="confidence/lora_llama/lora-conf-sft-4k-qkvo-r32-s500",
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

class Llama8BFTCode(Llama8B): 
    def __init__(
        self,
        model_name='meta-llama/Llama-3.1-8B-Instruct',
        id='Llama8B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="coding/lora_llama/code-sft-verify_7b_coding_1126-qkvo-r32-s211-lr20-b16"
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

class Llama8BFTDebug(Llama8B): 
    def __init__(
        self,
        model_name='meta-llama/Llama-3.1-8B-Instruct',
        id='Llama8B',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="debugging/lora_llama/debug-sft-all_true_4156-qkvo-r32-s779-lr20-b16",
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
        
class CLlama7B(LlamaBaseModel):
    def __init__(
        self,
        model_name='codellama/CodeLlama-7b-Instruct-hf',
        id='CLlama7B',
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
        
class CLlama7BFTRet(CLlama7B):
    def __init__(
        self,
        model_name='codellama/CodeLlama-7b-Instruct-hf',
        id='CLlama7BFTRet',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="retrieval/lora_codellama/ret-sft-merged_ret_true-qkvo-r32-s427-lr20-b16",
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
        
class CLlama7BFTPlan(CLlama7B):
    def __init__(
        self,
        model_name='codellama/CodeLlama-7b-Instruct-hf',
        id='CLlama7BFTPlan',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="planning/lora_codellama/plan-sft-verify_7b_planning_1126-qkvo-r32-s211-lr20-b16",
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
        
class CLlama7BFTConf(CLlama7B):
    def __init__(
        self,
        model_name='codellama/CodeLlama-7b-Instruct-hf',
        id='CLlama7BFTConf',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="confidence/lora_codellama/lora-conf-sft-4k-qkvo-r32-s500",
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
        
class CLlama7BFTCode(CLlama7B):
    def __init__(
        self,
        model_name='codellama/CodeLlama-7b-Instruct-hf',
        id='CLlama7BFTCode',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="coding/lora_codellama/code-sft-verify_7b_coding_1126-qkvo-r32-s211-lr20-b16",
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
        
        
class CLlama7BFTDebug(CLlama7B):
    def __init__(
        self,
        model_name='codellama/CodeLlama-7b-Instruct-hf',
        id='CLlama7BFTDebug',
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=8192,
        base_model=None,
        lora_path="debugging/lora_codellama/debug-sft-all_true_4156-qkvo-r32-s779-lr20-b16",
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