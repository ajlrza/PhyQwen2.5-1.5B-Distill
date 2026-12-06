import numpy as np

import torch, json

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

from peft import LoraConfig, TaskType, get_peft_model 
from trl import SFTTrainer, SFTConfig

@dataclass(slots=True)
class ModelInit:
    student_model: PreTrainedModel
    student_tokenizer: TokenizersBackend
    teacher_model: PreTrainedModel
    teacher_tokenizer: TokenizersBackend

@dataclass(slots=True)
class DatasetPipe:
    ug_physics_datasets: list[Dataset]
    ug_physics_unlisted: list[DatasetNotFoundError]

def model_init(student: str, teacher: str) -> ModelInit:

    quantize_config: BitsAndBytesConfig = BitsAndBytesConfig(load_in_8bit=True)

    student_model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(student, quantization_config=quantize_config, device_map="auto")
    student_tokenizer: TokenizersBackend = AutoTokenizer.from_pretrained(student)

    teacher_model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(teacher, quantization_config=quantize_config, device_map="auto")
    teacher_tokenizer: TokenizersBackend = AutoTokenizer.from_pretrained(teacher)

    if not hasattr(teacher_model, "visual"):
        print("No vision encoder layer detected.")
    else:
        print("Vision encoder layer detected.")

    lora_config: LoraConfig = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=4,
        lora_alpha=32,
        lora_dropout=0.1,
    )

    student_model = get_peft_model(student_model, lora_config, adapter_name="adapter")

    return ModelInit(
        student_model=student_model,
        student_tokenizer=student_tokenizer,
        teacher_model=teacher_model,
        teacher_tokenizer=teacher_tokenizer
    )

def _config_iter(dataset_repo: str, configs: list[str]) -> list[Dataset] | tuple[list[Dataset], list[DatasetNotFoundError]]:

    datasets: list[Dataset] = []
    unlisted: list[DatasetNotFoundError] = []
    
    for config in configs:

        try:
    
            loaded_ds: DatasetDict | DatasetNotFoundError = load_dataset(dataset_repo, config, None)
            strip_ds: Dataset = loaded_ds["en"].rename_column("problem", "text")
    
            train_ds: Dataset = strip_ds.remove_columns("index", "solution", "answers", "answer_type", "is_multiple_answer", "language", "level")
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

    if isinstance(datasets, list):
        datasets = concatenate_datasets(datasets)

    print(unlisted)
    print(datasets)

    return DatasetPipe(
        ug_physics_datasets=datasets,
        ug_physics_unlisted=unlisted
        )

def train(model: PreTrainedModel, ds: Dataset):

    trainer: SFTTrainer = SFTTrainer(
        model=model,
        args=SFTConfig(bf16=False, fp16=False),
        train_dataset=ds
    )
    trained: TrainOutput = trainer.train()

    return trained

if __name__ == "__main__":

    set_seed(42)

    device = "CUDA" if torch.cuda.is_available() else "CPU"

    if device == "CUDA":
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
    else:
        print("CPU detected, please use GPU.")

    models: ModelInit = model_init("qwen/Qwen2.5-1.5B", "qwen/Qwen3.8-27B")
    datasets: DatasetPipe = dataset_pipeline("UGPhysics/ugphysics")

    student: tuple[PreTrainedModel, TokenizersBackend] = (models.student_model, models.student_tokenizer)
    teacher: tuple[PreTrainedModel, TokenizersBackend] = (models.teacher_model, models.teacher_tokenizer)

    # Steps, losses, metrics
    train_outputs: list[TrainOutput] = []

    for dataset in datasets.ug_physics_datasets:
        
        model_result = train(student[0], dataset)
        train_outputs.append(model_result)