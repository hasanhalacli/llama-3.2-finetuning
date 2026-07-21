# Llama 3.2 Fine-tuning

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

Fine-tune Meta's Llama 3.2 models using QLoRA (Quantized Low-Rank Adaptation) for memory-efficient training.

## Features

- **QLoRA Training**: 4-bit quantization with LoRA for ~75% memory reduction
- **Multiple Formats**: Support for Alpaca, ShareGPT, and custom conversation formats
- **Dataset Preparation**: Tools for preparing and tokenizing training data
- **Evaluation Pipeline**: Perplexity calculation and benchmark integration
- **LoRA Merging**: Merge adapter weights into base model for inference
- **Multi-GPU**: Distributed training with Accelerate/DeepSpeed

## Project Structure

```
llama-3.2-finetuning/
├── src/llama_finetune/
│   ├── data/
│   │   ├── prepare.py          # Dataset preparation
│   │   ├── formats.py          # Alpaca, ShareGPT, conversation formats
│   │   └── tokenize.py         # Tokenization utilities
│   ├── training/
│   │   ├── qlora_config.py     # QLoRA configuration
│   │   ├── trainer.py          # SFTTrainer wrapper
│   │   └── callbacks.py        # Custom callbacks
│   ├── evaluation/
│   │   ├── evaluate.py         # Perplexity, generation eval
│   │   └── benchmark.py        # Standard benchmarks
│   ├── inference/
│   │   ├── generate.py         # Text generation
│   │   └── merge.py            # LoRA weight merging
│   └── utils/
│       ├── config.py           # Configuration management
│       └── logging.py          # Logging utilities
├── scripts/
│   ├── prepare_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── merge_lora.py
│   └── generate.py
├── configs/
│   ├── default.yaml
│   └── qlora.yaml
├── notebooks/
└── data/
```

## Quick Start

### Installation

```bash
git clone https://github.com/hasanhalacli/llama-3.2-finetuning.git
cd llama-3.2-finetuning

# Using uv (recommended)
uv sync

# Or pip
pip install -e .
```

### Environment Setup

```bash
cp .env.example .env
# Add your Hugging Face token
```

### Prepare Data

```bash
# From Alpaca format
python scripts/prepare_data.py \
    --input data/raw/alpaca.json \
    --output data/processed/train.jsonl \
    --format alpaca

# From ShareGPT format
python scripts/prepare_data.py \
    --input data/raw/sharegpt.json \
    --output data/processed/train.jsonl \
    --format sharegpt
```

### Fine-tune with QLoRA

```bash
python scripts/train.py \
    --model_name meta-llama/Llama-3.2-3B \
    --dataset_path data/processed/train.jsonl \
    --output_dir outputs/llama-3.2-3b-qlora \
    --config configs/qlora.yaml
```

### Merge LoRA Weights

```bash
python scripts/merge_lora.py \
    --base_model meta-llama/Llama-3.2-3B \
    --adapter_path outputs/llama-3.2-3b-qlora \
    --output_path outputs/llama-3.2-3b-merged
```

### Generate Text

```bash
python scripts/generate.py \
    --model_path outputs/llama-3.2-3b-merged \
    --prompt "What is machine learning?"
```

## Data Formats

### Alpaca Format
```json
{
    "instruction": "Explain photosynthesis",
    "input": "",
    "output": "Photosynthesis is the process..."
}
```

### ShareGPT Format
```json
{
    "conversations": [
        {"from": "human", "value": "Hello"},
        {"from": "gpt", "value": "Hi! How can I help?"}
    ]
}
```

### Conversation Format
```json
{
    "messages": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi! How can I help?"}
    ]
}
```

## QLoRA Configuration

```yaml
# configs/qlora.yaml
quantization:
  load_in_4bit: true
  bnb_4bit_compute_dtype: bfloat16
  bnb_4bit_quant_type: nf4
  bnb_4bit_use_double_quant: true

lora:
  r: 64
  lora_alpha: 16
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj
  lora_dropout: 0.05
  bias: none
  task_type: CAUSAL_LM

training:
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  num_train_epochs: 3
  warmup_ratio: 0.03
  lr_scheduler_type: cosine
  max_seq_length: 2048
  fp16: false
  bf16: true
```

## Memory Requirements

| Model | Full Fine-tune | QLoRA (4-bit) |
|-------|---------------|---------------|
| Llama 3.2 1B | 8 GB | 4 GB |
| Llama 3.2 3B | 24 GB | 8 GB |
| Llama 3.2 11B | 80 GB | 24 GB |

## Results

| Model | Method | Dataset | Perplexity |
|-------|--------|---------|------------|
| Llama 3.2 3B | Base | - | 8.2 |
| Llama 3.2 3B | QLoRA | Custom | 6.8 |

## Requirements

- Python 3.10+
- PyTorch 2.1+
- CUDA 11.8+ or 12.x
- GPU with 8GB+ VRAM (for 3B model with QLoRA)

## License

MIT License - see [LICENSE](LICENSE)

## Author

**Hasan Halacli** — AI Solution Architect & Technical Lead

[Portfolio](https://www.halacli.com/) · [Blog](https://www.halacli.com/blog.html) · [LinkedIn](https://www.linkedin.com/in/hasan-h-326b5a171/) · [GitHub](https://github.com/hasanhalacli)

## Acknowledgments

- [Meta Llama 3.2](https://huggingface.co/meta-llama)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [PEFT (QLoRA)](https://github.com/huggingface/peft)
- [TRL](https://github.com/huggingface/trl)
