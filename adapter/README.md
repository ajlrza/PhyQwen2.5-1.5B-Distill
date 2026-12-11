# Adapter

This folder serves as the entry point for the fine-tuned model's adapter where you can plug it into 
HuggingFace's Peft Model loader. It is essentially the updated weights coming from Supervised Fine-Tuning.

# How To Use

1. Install the ```.safetensors``` file, those are the weights
2. import ```PeftModel``` from ```peft``` library
3. write
   ```python
     PeftModel.from_pretrained(BASE_MODEL, PATH_TO_ADAPTER)
   ```
4. PhyQwen2.5-1.5B-Distill now loaded
