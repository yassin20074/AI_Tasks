from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM

import torch

model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(model_name)

inputs = tokenizer(
    "AI will change",
    return_tensors="pt"
)

outputs = model.generate(
    **inputs,
    max_new_tokens=40
)

 
yassin= tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

print(yassin)