import numpy as np
import torch, json

from trl import SFTTrainer
from peft import LoraConfig

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    set_seed
)
from datasets import (
    get_dataset_config_names, 
    load_dataset,
    load,
    dataset_dict
)

device = "CUDA" if torch.cuda.is_available else "CPU"

set_seed(42)

UG_PHYSICS_CONFIGS: list[str] = get_dataset_config_names("UGPhysics/ugphysics")
UG_PHYSICS_DS: list[dataset_dict.DatasetDict] = []
UG_PHYSICS_UNLISTED_DS: list[load.DatasetNotFoundError] = []

for config in UG_PHYSICS_CONFIGS:
    try:
        UG_PHYSICS_DS.append(load_dataset("UGPhysics/ugphysics", config))
    except:
        UG_PHYSICS_UNLISTED_DS.append(config)
        
print(UG_PHYSICS_UNLISTED_DS)
print(UG_PHYSICS_DS)

model: PreTrainedModel = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B")
tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=128,
        lora_alpha=128,
        bias="None",
    )

def train(model: PreTrainedModel, ds: dataset_dict.DatasetDict, config, epoch: int = 10):
    adam_optim = torch.optim.AdamW(
        model.parameters()
    )
    trainer = SFTTrainer(
        model=model,
        train_dataset=ds,
        peft_config=config,
        num_train_epochs=epoch,
        optimizers=(adam_optim, None)
    )
    trained = trainer.train()
    return trained


for dataset in UG_PHYSICS_DS:
    
    model = train(model, dataset,)