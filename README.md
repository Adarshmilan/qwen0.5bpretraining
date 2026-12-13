# Gandhi LoRA adapter for Qwen2.5

This project continues pretraining `Qwen/Qwen2.5-0.5B-Instruct` on English text from *The Collected Works of Mahatma Gandhi*. The final model is **`gandhi-adapter_allstepsompc`**. Download the adapter from [AdarshMilan/qwen2.5-0.5b-gandhi-collected-works-lora on Hugging Face](https://huggingface.co/AdarshMilan/qwen2.5-0.5b-gandhi-collected-works-lora).

The GitHub repository contains the source code and experiment notes. Git ignores the base model in `base/`, the corpus and generated data in `data/`, and local adapters and checkpoints. After cloning, download the two model components below. You only need the corpus if you want to prepare training or validation data.

The checkpoint contains PEFT LoRA weights and configuration. For inference, load it on top of the original Qwen model.

## Run the final model locally

From the repository root, use Python 3.14 and `uv`. These commands install the dependencies, download the Qwen weights and tokenizer into `base/`, and download the final adapter into `gandhi-adapter-allstepsompc/`. The local directory uses hyphens to match the scripts and notebook.

```sh
uv sync
uvx --from huggingface-hub hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir base
uvx --from huggingface-hub hf download AdarshMilan/qwen2.5-0.5b-gandhi-collected-works-lora \
  adapter_config.json adapter_model.safetensors --local-dir gandhi-adapter-allstepsompc
```

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("./base", local_files_only=True)
base = AutoModelForCausalLM.from_pretrained("./base", local_files_only=True)
model = PeftModel.from_pretrained(base, "./gandhi-adapter-allstepsompc")
model = model.to(device).eval()

inputs = tokenizer.apply_chat_template(
    [{"role": "user", "content": "How can I stand my ground and still listen?"}],
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to(device)

with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=100, do_sample=True, temperature=0.8)

new_tokens = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
```

[read.ipynb](read.ipynb) includes a CUDA generation example and explores next-token scores and sampling. [main.py](main.py) is a CUDA smoke test for the base model.

## Prepare data and train

1. Create `data/` and prepare `data/train.txt` and `data/validation.txt`. To reproduce the notebook's split, load the corpus JSON into `data` before running the split cell in [read.ipynb](read.ipynb). The local corpus file is `data/gandijson/gandijson.json` and contains records with a `contents` field. The cell strips numeric markers such as `{123}` and assigns each nonempty record to validation with 5% probability using seed 42.
2. Run the commands below from the repository root. Tokenization uses the local base tokenizer without adding special tokens. The block builder concatenates tokens within each split, writes complete 256-token blocks, and drops the incomplete tail.

```sh
uv run python tokenizedata.py
uv run python makeblock.py
uv run python train_first_blocks.py
```

Training requires CUDA and writes to `gandhi-adapter-allstepsompc/`. The script runs one optimizer step per training block for a single pass over the training file. It uses LoRA rank 8 and alpha 16 on `q_proj` and `v_proj`, with AdamW at a learning rate of `1e-4`. The local prepared data contains 67,328 training blocks and 4,101 validation blocks.

## Evaluation

The recorded results measure mean next-token loss over the first 10 held-out 256-token blocks. Lower is better.

| Model | Mean validation loss | Evaluation command |
| --- | ---: | --- |
| Qwen2.5-0.5B-Instruct | 3.2553 | `uv run python baselineloss.py` |
| Earlier 8-step adapter | 3.2454 | `uv run python test_adapter.py` |
| **Final adapter** | **3.1922** | `uv run python test_fulladapter.py` |

The 8-step evaluation requires the separate `gandhi-adapter-8steps/` checkpoint. [response.md](response.md) records the loss values and sample generations. Some samples drift into letter-like continuations. The loss measures prediction on this small validation sample. Conversational quality and historical accuracy were not evaluated systematically.
