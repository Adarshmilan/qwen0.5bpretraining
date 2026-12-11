import json
from itertools import islice

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

torch.manual_seed(42)

# Load your starting model on the CPU and attach a small trainable adapter.
base = AutoModelForCausalLM.from_pretrained("./base", local_files_only=True)
model = get_peft_model(base.float(), LoraConfig(
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj"],
    r=8,
    lora_alpha=16,
))
model.train()
model.print_trainable_parameters()



trainable = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable, lr=1e-4)

with open("data/train_blocks.jsonl", encoding="utf-8") as file:
    for step, line in enumerate(islice(file, 8), start=1):
        ids = torch.tensor([json.loads(line)["input_ids"][:128]])

        optimizer.zero_grad()
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward()
        optimizer.step()

        print(f"Step {step}: training loss = {loss.item():.4f}", flush=True)

model.save_pretrained("gandhi-adapter-8steps")