import torch

from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("./base", local_files_only=True).to("cuda")
print(type(model).__name__, model.device)

from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("./base", local_files_only=True)


inputs = tokenizer("My parcel is late.", add_special_tokens=False, return_tensors="pt")

inputs = inputs.to(model.device)

model.eval()

with torch.inference_mode():
    output = model(**inputs)


print(output.logits.shape)

scores = output.logits[0, -1]           # Scores at the last input position
next_id = scores.argmax().item()        # ID of the highest-scoring token
print(next_id, repr(tokenizer.decode([next_id])))