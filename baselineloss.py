import json
from itertools import islice

import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("./base", local_files_only=True)
model.eval()
losses = []

with open("data/validation_blocks.jsonl", encoding="utf-8") as file:
    with torch.inference_mode():
        for line in islice(file, 10):
            ids = torch.tensor([json.loads(line)["input_ids"]])
            result = model(input_ids=ids, labels=ids)
            losses.append(result.loss.item())

print(losses)

print(f"Baseline loss over {len(losses)} blocks: {sum(losses) / len(losses):.4f}")