import numpy as np
import torch, json

from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, PeftModel

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    set_seed,
    trainer_utils
)
from datasets import (
    get_dataset_config_names, 
    load_dataset,
    load,
    dataset_dict,
)

device = "CUDA" if torch.cuda.is_available else "CPU"

set_seed(42)

UG_PHYSICS_CONFIGS: list[str] = get_dataset_config_names("UGPhysics/ugphysics")
UG_PHYSICS_DS: list[dataset_dict.DatasetDict] = []
UG_PHYSICS_UNLISTED_DS: list[load.DatasetNotFoundError] = []

for config in UG_PHYSICS_CONFIGS:
    try:
        loaded_ds = load_dataset("UGPhysics/ugphysics", config, None)
        strip_ds = loaded_ds["en"].rename_column("problem", "text")
        train_ds = strip_ds.remove_columns("index", "solution", "answers", "answer_type", "is_multiple_answer", "language", "level")
        UG_PHYSICS_DS.append(train_ds)
    except:
        UG_PHYSICS_UNLISTED_DS.append(config)
        
print(UG_PHYSICS_UNLISTED_DS)
print(UG_PHYSICS_DS)

# Fp16 for SFTTrainer, enable auto for distribution
STUDENT_MODEL = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.float16, device_map="auto")
STUDENT_TOKENIZER = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")

#STUDENT_MODEL_CONFIG = STUDENT_MODEL.config.to_dict()
#STUDENT_MODEL_TOKENIZER_CONFIG = STUDENT_TOKENIZER.config.to_dict()
#STUDENT_MODEL_VOCAB = STUDENT_MODEL_CONFIG["Vocab"]

#TEACHER_MODEL = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.8-27B")
#TEACHER_TOKENIZER = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.8-27B")

lora = LoraConfig(
    task_type="CAUSAL_LM",
    r=128,
    lora_alpha=128,
    bias="None",
)

def train(model: PreTrainedModel, ds: dataset_dict.DatasetDict):
    adam_optim = torch.optim.AdamW(
        model.parameters()
    )
    trainer = SFTTrainer(
        model=model,
        train_dataset=ds,
        peft_config=lora,
        optimizers=(adam_optim, None),
        train_dataset=load_dataset(UG_PHYSICS_DS[0]["en"], split="train")
    )
    trained = trainer.train()
    return trained

if __name__ == "__main__":

    # Steps, losses, metrics
    train_outputs: list[trainer_utils.TrainOutput] = []

    for dataset in UG_PHYSICS_DS:
        
        model_result = train(STUDENT_MODEL, dataset)
        train_outputs.append(model_result)