import numpy as np
import torch, json
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from datasets import concatenate_datasets, get_dataset_config_names, load_dataset

UG_PHYSICS_CONFIGS = get_dataset_config_names("UGPhysics/ugphysics")
UG_PHYSICS_DS = []
UG_PHYSICS_UNLISTED_DS = []

for config in UG_PHYSICS_CONFIGS:
    try:
        UG_PHYSICS_DS.append(load_dataset("UGPhysics/ugphysics", config))
    except:
        UG_PHYSICS_UNLISTED_DS.append(config)
        
print(UG_PHYSICS_UNLISTED_DS)
print(UG_PHYSICS_DS)

MODEL = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B")
TOKENIZER = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")

def train(model, ds, config, epoch):
    adam_optim = torch.optim.AdamW(
        model.parameters(),
        lr=lr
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