from utils.prompt_formatter import formatting_prompts_func
from configs.lora_config import lora_config
from configs.train_config import train_config
from trainer.trainer import get_trainer
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
from datasets import Dataset
import pandas as pd

def main():

    model_name = "/media/eriksen/6EAC5A94AC5A56A5/gpt-financial-pre/qwen1.5-4b-chat"   #模型路径要改
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="cuda:0")
    
    train_jsonl_path = "/media/eriksen/6EAC5A94AC5A56A5/gpt-financial-pre/stage1_testdata_sample.json"   #微调数据集路径要改
    #train_df = pd.read_json(train_jsonl_path, lines=False)[2:100]
    with open(train_jsonl_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
        
    # 转换为Dataset对象
    dataset = Dataset.from_list(data)
    dataset = dataset.map(lambda x: formatting_prompts_func(x, tokenizer), batched=True)
    
    trainer = get_trainer(model, tokenizer, dataset, train_config, lora_config)
    trainer.train()
    trainer.save_model("./result/qwen1.5-lora-model/")   #模型保存路径要改

if __name__ == "__main__":
    main()
