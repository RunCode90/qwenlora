from transformers import AutoTokenizer, AutoModelForCausalLM
import json
from datasets import Dataset
from peft import PeftModel
import torch

def merge_fn():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_name = "/media/eriksen/6EAC5A94AC5A56A5/gpt-financial-pre/qwen1.5-4b-chat"  #模型路径要改
    model_path_lora = "/media/eriksen/6EAC5A94AC5A56A5/gpt-financial-pre/qwen-lora/result/checkpoint-10"  #lora模型路径要改
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, trust_remote_code=True)
    # 加载模型到GPU
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map={"": device})
    # 获取PEFT模型，加载基础模型和lora调优后的模型
    newModel = PeftModel.from_pretrained(model, model_path_lora)
    # 合并模型.
    mergedModel= newModel.merge_and_unload()
    # 保存合并模型
    merge_model_path = "/media/eriksen/6EAC5A94AC5A56A5/gpt-financial-pre/qwen-lora/merge/qwen1.5-4b-merge"   #merge模型路径要改
    mergedModel.save_pretrained(merge_model_path)
    # 保存分词相关配置
    tokenizer.save_pretrained(merge_model_path)

merge_fn()
