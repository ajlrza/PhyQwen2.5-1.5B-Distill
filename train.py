import numpy as np
import torch, json

import numpy as np
import torch, json

from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed, BitsAndBytesConfig
from datasets import concatenate_datasets, get_dataset_config_names, load_dataset

from peft import LoraConfig, TaskType, get_peft_model 

from trl import SFTTrainer, SFTConfig

device = "CUDA" if torch.cuda.is_available else "CPU"

if device == "CUDA":
    for i in range(torch.cuda.device_count()):
        device_name = torch.cuda.get_device_name(i)
        
        free_mem, total_mem = torch.cuda.mem_get_info(i)
        used_mem = total_mem - free_mem
        
        allocated = torch.cuda.memory_allocated(i)
        reserved = torch.cuda.memory_reserved(i)
        to_gb = lambda b: b / (1024 ** 3)
        
        print(f"GPU {i}: {device_name}")
        print(f"Memory Used : {to_gb(used_mem):.2f} GB / {to_gb(total_mem):.2f} GB")
        print(f"Memory Allocated   : {to_gb(allocated):.2f} GB")
        print(f"Memory Reserved    : {to_gb(reserved):.2f} GB\n")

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

quantize_config = BitsAndBytesConfig(load_in_8bit=True)

STUDENT_MODEL = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", quantization_config=quantize_config, device_map="auto")
STUDENT_TOKENIZER = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")

TEACHER_MODEL = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.8-27B", quantization_config=quantize_config, device_map="auto")
TEACHER_TOKENIZER = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B")

if not hasattr(TEACHER_MODEL, "visual"):
    print("No vision encoder layer detected.")
else:
    print("Vision encoder layer detected.")

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False,
    r=4,
    lora_alpha=32,
    lora_dropout=0.1,
)

STUDENT_MODEL = get_peft_model(STUDENT_MODEL, lora_config, adapter_name="adapter")

def train(model: PreTrainedModel, ds: dataset_dict.DatasetDict):
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(bf16=False, fp16=False),
        train_dataset=ds
    )
    trained = trainer.train()
    return trained

if __name__ == "__main__":

    # Steps, losses, metrics
    train_outputs: list[trainer_utils.TrainOutput] = []

    for dataset in UG_PHYSICS_DS:
        
        model_result = train(STUDENT_MODEL, dataset)
        train_outputs.append(model_result)
