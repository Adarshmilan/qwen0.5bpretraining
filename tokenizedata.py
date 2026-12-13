import json
from pathlib import Path
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./base", local_files_only=True)

for split in ("train", "validation"):
    source = Path(f"data/{split}.txt")
    with source.open(encoding="utf-8") as text, \
         Path(f"data/{split}_tokens.jsonl").open("w", encoding="utf-8") as output:
        for line in text:
            ids = tokenizer.encode(line, add_special_tokens=False)
            output.write(json.dumps({"input_ids": ids}) + "\n")