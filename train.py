import numpy as np

import torch, json, sys

from dataclasses import dataclass

from typing import Literal

from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    set_seed, 
    BitsAndBytesConfig,
    PreTrainedModel,
)

from transformers.tokenization_utils_tokenizers import TokenizersBackend
from transformers.trainer_utils import TrainOutput

from datasets.dataset_dict import Dataset, DatasetDict
from datasets.load import DatasetNotFoundError

from datasets import (
    get_dataset_config_names, 
    load_dataset,
    concatenate_datasets,
    get_dataset_default_config_name
)

from peft import (
    LoraConfig, 
    TaskType, 
    get_peft_model, 
    PeftModel, 
    PeftModelForCausalLM
)

from trl import (
    SFTTrainer,
    GRPOTrainer, 
    DistillationTrainer,
    SFTConfig
)

@dataclass(slots=True)
class ModelsInit:
    student_base_model: PreTrainedModel
    student_tokenizer: TokenizersBackend
    teacher_base_model: PreTrainedModel
    teacher_tokenizer: TokenizersBackend
    student_peft_model: PeftModel

@dataclass(slots=True)
class DatasetPipe:
    ug_physics_datasets: list[Dataset]
    ug_physics_unlisted: list[DatasetNotFoundError]

def _memory_cleaner(to_clean: list) -> None:

    if len(to_clean) > 1:
        for object in to_clean:
            del object

    del to_clean[0]

    torch.cuda.empty_cache()

    for i in range(torch.cuda.device_count()):

        device_name: str = torch.cuda.get_device_name(i)
        free_mem, total_mem = torch.cuda.mem_get_info(i)

        used_mem: int = total_mem - free_mem
        allocated: int = torch.cuda.memory_allocated(i)

        reserved: int = torch.cuda.memory_reserved(i)
        to_gb: float = lambda b: b / (1024 ** 3)
        
        print(f"GPU {i}: {device_name}")
        print(f"Memory Used : {to_gb(used_mem):.2f} GB / {to_gb(total_mem):.2f} GB")
        print(f"Memory Allocated   : {to_gb(allocated):.2f} GB")
        print(f"Memory Reserved    : {to_gb(reserved):.2f} GB\n")

    return

def model_init(student: str, teacher: str) -> ModelsInit:

    quantize_config: BitsAndBytesConfig = BitsAndBytesConfig(load_in_8bit=True)

    student_model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(student, quantization_config=quantize_config, device_map="auto")
    student_tokenizer: TokenizersBackend = AutoTokenizer.from_pretrained(student)

    teacher_model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(teacher, quantization_config=quantize_config, device_map="auto") 
    teacher_tokenizer: TokenizersBackend = AutoTokenizer.from_pretrained(teacher) 

    if hasattr(teacher_model, "visual") and teacher_model:

        print("Vision encoder layer detected, possible increase in memory.")
        print("Cleaning model initialization..")

        _memory_cleaner([teacher_model, teacher_tokenizer, student_model, student_tokenizer, quantize_config])
        print("Re-run again")
        return

    elif not hasattr(teacher_model, "visual") and teacher_model:
        print("No vision encoder layer detected.")

    lora_config: LoraConfig = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=4,
        lora_alpha=32,
        lora_dropout=0.1,
    )

    student_peft_model = get_peft_model(student_model, lora_config, adapter_name="adapter")

    return ModelsInit(
        student_base_model=student_model,
        student_tokenizer=student_tokenizer,
        teacher_base_model=teacher_model,
        teacher_tokenizer=teacher_tokenizer,
        student_peft_model=student_peft_model
    )

def _config_iter(dataset_repo: str, configs: list[str]) -> list[Dataset] | tuple[list[Dataset], list[DatasetNotFoundError]]:

    datasets: list[Dataset] = []
    unlisted: list[DatasetNotFoundError] = []
    
    for config in configs:

        try:
    
            loaded_ds: DatasetDict | DatasetNotFoundError = load_dataset(dataset_repo, config, None)
            strip_ds: Dataset = loaded_ds["en"].rename_column("problem", "text")
    
            train_ds: Dataset = strip_ds.remove_columns("index", "answers", "answer_type", "is_multiple_answer", "language", "level")
            train_ds = train_ds.map(
                lambda train: {
                    "text": [
                        (
                            "Below is a physics question. "
                            "Write a solution in latex format.\n\n"
                            f"### Problem:\n{problem}\n\n"
                            "### Solution:\n"
                        )
                        for problem in train["text"]
                    ]
                },
                batched=True,
            )
                        
            datasets.append(train_ds)
    
        except Exception as e:
    
            print(e)
            unlisted.append(config)

    return (datasets, unlisted)

def dataset_pipeline(dataset_repo: str) -> DatasetPipe | Literal[False]:

    configs: list[str] = get_dataset_config_names(dataset_repo)    
    datasets: list[Dataset] | Dataset = []
    unlisted: list[DatasetNotFoundError] = []

    if len(configs) == 0:

        config_name: str | None = get_dataset_default_config_name(dataset_repo)

        if (config_name == None):
            return False

        datasets: Dataset = load_dataset(dataset_repo, config_name)

    elif len(configs) == 1:
        datasets: Dataset = load_dataset(dataset_repo, configs[0])

    else:

        iterated_configs = _config_iter(dataset_repo, configs)

        if isinstance(iterated_configs, tuple):
            datasets, unlisted = iterated_configs
        elif isinstance(iterated_configs, list):
            datasets = iterated_configs

    return DatasetPipe(
        ug_physics_datasets=datasets,
        ug_physics_unlisted=unlisted
        )

def train(model: PreTrainedModel, ds: Dataset):

    sft_trainer: SFTTrainer = SFTTrainer(
        model=model,
        args=SFTConfig(bf16=False, fp16=False),
        train_dataset=ds
    )
    trained: TrainOutput = sft_trainer.train()

    grpo_trainer: GRPOTrainer = GRPOTrainer(

    )

    distill_trainer: DistillationTrainer = DistillationTrainer(

    )

    return trained

if __name__ == "__main__":

    set_seed(42)

    device = "CUDA" if torch.cuda.is_available() else "CPU"
    print(device)

    models: ModelsInit = model_init("qwen/Qwen2.5-1.5B", "qwen/Qwen3.8-27B")
    datasets: DatasetPipe = dataset_pipeline("UGPhysics/ugphysics")

    student: tuple[PreTrainedModel, TokenizersBackend] = (models.student_base_model, models.student_tokenizer)
    teacher: tuple[PreTrainedModel, TokenizersBackend] = (models.teacher_base_model, models.teacher_tokenizer)
    peft: PeftModel = models.student_peft_model

    if not (datasets.ug_physics_datasets):
        print("No dataset config name found.")
        sys.exit(0)

    print(datasets.ug_physics_unlisted)
    
    peft_model_result = train(peft, datasets.ug_physics_datasets)
    print(peft_model_result)

    peft.save_pretrained("Fine-tuned Student")   
    finetuned_student: PeftModelForCausalLM = PeftModel.from_pretrained(student[0], "Fine-tuned Student")

    with torch.inference_mode():
        finetuned_student.eval()