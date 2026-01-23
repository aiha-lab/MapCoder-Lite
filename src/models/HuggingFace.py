import os
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
from .Base import BaseModel
from peft import PeftModel, LoraConfig, get_peft_model

# Set location of LoRA config file to "/home/woongq/MapCoder-aiha/train/"
train_path = "/home/woongq/MapCoder-aiha/train/"

class HuggingFaceBaseModel(BaseModel):
    def __init__(
        self,
        model_name='mistralai/Mistral-7B-Instruct-v0.3',
        id="Mistral",
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=16384,
        fine_tuned=False,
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
    
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # If fine-tuned model, load the model with LoRA configuration
        if fine_tuned and lora_path and base_model:
            lora_config_path = os.path.join(train_path, lora_path)
            self.model = PeftModel.from_pretrained(base_model.model, lora_config_path)
            # lora_config=LoraConfig.from_pretrained(lora_config_path)
            # self.model = get_peft_model(base_model, lora_config)
        
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, 
                device_map="auto", 
                torch_dtype="auto"
            )
                
        # self.model.to(self.device)

    def prompt(self, processed_input: list[dict]):
        # Generate prompt text
        prompt_text = [{"role": processed_input[0]["role"], "content": processed_input[0]["content"]}] 
        
        # format and tokenize the tool use prompt 
        inputs = self.tokenizer.apply_chat_template(
            prompt_text,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)
        
        # Set max length
        # max_length = prompt_tokens + self.max_tokens
        self.model.eval()
        # Generate text
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.max_tokens,
            # temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            do_sample=True,
            max_time=180,
            # pad_token_id=self.tokenizer.eos_token_id,
            # eos_token_id=self.tokenizer.eos_token_id,
        )

        # Decode generated text
        generated_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # Calculate number of tokens
        total_tokens = output_ids.size(1)
        prompt_tokens = inputs['input_ids'].size(1)
        completion_tokens = total_tokens - prompt_tokens
        
        # Extract response text from the assistant
        response_text = generated_text[len(prompt_text[0]['content']):].strip()

        return response_text, prompt_tokens, completion_tokens


class Mistral(HuggingFaceBaseModel):
    def __init__(
        self,
        model_name='mistralai/Mistral-7B-Instruct-v0.3',
        id="Mistral",
        device=None,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        max_tokens=16384,
    ):
        super().__init__(
            model_name=model_name,
            id=id,
            device=device,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
       )