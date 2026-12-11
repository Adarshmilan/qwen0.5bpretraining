import json

block_size = 256

for split in ("train", "validation"):
    buffer = []
    count = 0

    with open(f"data/{split}_tokens.jsonl", encoding="utf-8") as source, \
         open(f"data/{split}_blocks.jsonl", "w", encoding="utf-8") as output:
        for line in source:
            buffer.extend(json.loads(line)["input_ids"])

            while len(buffer) >= block_size:
                block = buffer[:block_size]
                output.write(json.dumps({"input_ids": block}) + "\n")
                buffer = buffer[block_size:]
                count += 1

    print(f"{split}: {count} blocks, {len(buffer)} leftover tokens")