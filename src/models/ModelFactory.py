from models.Gemini import Gemini
from models.OpenAI import ChatGPT
# from models.OpenAI import GPT4
from models.OpenAI import DeepSeekV3
from models.HuggingFace import Mistral
from models.Qwen import Qwen7B, Qwen32B, Qwen14B
from models.Qwen import Qwen7BFTRet, Qwen7BFTPlan, Qwen7BFTConf, Qwen7BFTCode, Qwen7BFTDebug
from models.Qwen import QwenC7B
from models.Qwen import QwenC7BFTRet, QwenC7BFTPlan, QwenC7BFTCode, QwenC7BFTConf, QwenC7BFTDebug
from models.Qwen import R1DistillQwen7B
from models.Llama import Llama8B, CLlama7B
from models.Llama import Llama8BFTRet, Llama8BFTPlan, Llama8BFTConf, Llama8BFTCode, Llama8BFTDebug
from models.Llama import CLlama7BFTRet, CLlama7BFTPlan, CLlama7BFTConf, CLlama7BFTCode, CLlama7BFTDebug
from models.vllm import VLLM_Qwen32B, VLLM_Qwen14B, VLLM_Qwen7B, VLLM_Qwen3_8B, VLLM_Qwen3_32B

class ModelFactory:
    @staticmethod
    def get_model_class(model_name, base_model=None):
        if model_name == "None":
            return None
        elif model_name == "Gemini":
            return Gemini
        elif model_name == "ChatGPT":
            return ChatGPT
        elif model_name == "GPT4":
            return GPT4
        elif model_name == "Mistral":
            return Mistral
        elif model_name == "Qwen32B":
            return Qwen32B
        elif model_name == "Qwen14B":
            return Qwen14B
        elif model_name == "Qwen7B":
            return Qwen7B
        elif model_name == "Qwen7BFTRet":
            return Qwen7BFTRet
        elif model_name == "Qwen7BFTPlan":
            return Qwen7BFTPlan
        elif model_name == "Qwen7BFTConf":
            return Qwen7BFTConf
        elif model_name == "Qwen7BFTCode":
            return Qwen7BFTCode
        elif model_name == "Qwen7BFTDebug":
            return Qwen7BFTDebug
        elif model_name == "R1DistillQwen7B":
            return R1DistillQwen7B
        # Qwen-Coder
        elif model_name == "QwenC7B":
            return QwenC7B
        elif model_name == 'QwenC7BFTRet':
            return QwenC7BFTRet
        elif model_name == 'QwenC7BFTPlan':
            return QwenC7BFTPlan
        elif model_name == 'QwenC7BFTCode':
            return QwenC7BFTCode
        elif model_name == 'QwenC7BFTConf':
            return QwenC7BFTConf
        elif model_name == 'QwenC7BFTDebug':
            return QwenC7BFTDebug
        # Llama
        elif model_name == "Llama8B":
            return Llama8B
        elif model_name == "Llama8BFTRet":
            return Llama8BFTRet
        elif model_name == "Llama8BFTPlan":
            return Llama8BFTPlan
        elif model_name == "Llama8BFTConf":
            return Llama8BFTConf
        elif model_name == "Llama8BFTCode":
            return Llama8BFTCode
        elif model_name == "Llama8BFTDebug":
            return Llama8BFTDebug
        elif model_name == "DeepSeekV3":
            return DeepSeekV3
        elif model_name == "VLLM_Qwen14B":
            return VLLM_Qwen14B
        elif model_name == "VLLM_Qwen7B":
            return VLLM_Qwen7B
        elif model_name == "VLLM_Qwen32B":
            return VLLM_Qwen32B
        elif model_name == "VLLM_Qwen3_8B":
            return VLLM_Qwen3_8B
        elif model_name == "VLLM_Qwen3_32B":
            return VLLM_Qwen3_32B
        elif model_name == "CLlama7B":
            return CLlama7B
        elif model_name == "CLlama7BFTRet":
            return CLlama7BFTRet
        elif model_name == "CLlama7BFTPlan":
            return CLlama7BFTPlan
        elif model_name == "CLlama7BFTConf":
            return CLlama7BFTConf
        elif model_name == "CLlama7BFTCode":
            return CLlama7BFTCode
        elif model_name == "CLlama7BFTDebug":
            return CLlama7BFTDebug
        else:
            raise Exception(f"Unknown model name {model_name}")