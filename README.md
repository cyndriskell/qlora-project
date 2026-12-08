# QLoRA Fine-Tuning for Natural Language to Shell Commands

This project uses LoRA/QLoRA to fine-tune a small open-source language model so it can translate natural language requests into shell commands, running entirely on local hardware. For example:

> Show me the 10 most recently modified python files in this directory

```sh
find . -name '*.py' -type f -printf '%T@ %p\n' | sort -rn | head -10 | cut -d' ' -f2-
```

The fine-tuned model's outputs are then compared with the base model's to measure improvements in accuracy and response quality.

The base model is [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), chosen because its out-of-the-box NL-to-Bash accuracy is modest, leaving room for fine-tuning to show a clear improvement.

Training uses QLoRA (4-bit quantization + LoRA) to keep memory use low on a single Colab NVIDIA GPU, with Hugging Face [PEFT](https://github.com/huggingface/peft) for the adapters and [TRL](https://github.com/huggingface/trl) for supervised fine-tuning.

## Results

The trained adapter can be found in the sample_outputs directory, it is a split file which should be cat'd together (cat qwen* > qwen~.tar.gz) before untaring

## Team

| Name | GitHub |
| --- | --- |
| Cynthia Driskell | [@cyndriskell](https://github.com/cyndriskell) |

## Datasets

- **NL2Bash** — ~10k English descriptions paired with Bash one-liners. Lin et al., 2018. https://github.com/TellinaTool/nl2bash (paper: https://arxiv.org/abs/1802.08979)

## References

- LoRA: Low-Rank Adaptation of Large Language Models — https://arxiv.org/abs/2106.09685
- QLoRA: Efficient Finetuning of Quantized LLMs — https://arxiv.org/abs/2305.14314
