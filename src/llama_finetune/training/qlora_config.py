"""QLoRA configuration for Llama fine-tuning."""

from dataclasses import dataclass, field
from typing import List, Optional

import torch
from peft import LoraConfig, TaskType
from transformers import BitsAndBytesConfig


@dataclass
class QLoRAConfig:
    """Configuration for QLoRA training."""

    # LoRA parameters
    r: int = 64
    lora_alpha: int = 16
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])
    lora_dropout: float = 0.05
    bias: str = "none"

    # Quantization parameters
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True


def create_quantization_config(config: Optional[QLoRAConfig] = None) -> BitsAndBytesConfig:
    """Create BitsAndBytes quantization config.

    Args:
        config: QLoRA configuration. Uses defaults if None.

    Returns:
        BitsAndBytesConfig for 4-bit quantization.
    """
    config = config or QLoRAConfig()

    compute_dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    return BitsAndBytesConfig(
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_compute_dtype=compute_dtype_map.get(
            config.bnb_4bit_compute_dtype, torch.bfloat16
        ),
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
    )


def create_qlora_config(config: Optional[QLoRAConfig] = None) -> LoraConfig:
    """Create LoRA configuration for PEFT.

    Args:
        config: QLoRA configuration. Uses defaults if None.

    Returns:
        LoraConfig for PEFT.
    """
    config = config or QLoRAConfig()

    return LoraConfig(
        r=config.r,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        lora_dropout=config.lora_dropout,
        bias=config.bias,
        task_type=TaskType.CAUSAL_LM,
    )


def count_parameters(model) -> dict:
    """Count model parameters.

    Args:
        model: PyTorch model.

    Returns:
        Dictionary with parameter counts.
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    return {
        "trainable": trainable,
        "total": total,
        "trainable_percent": 100 * trainable / total if total > 0 else 0,
    }


def get_default_target_modules(model_type: str = "llama") -> List[str]:
    """Get default target modules for a model type.

    Args:
        model_type: Model architecture type.

    Returns:
        List of module names to apply LoRA.
    """
    module_map = {
        "llama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "mistral": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "phi": ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
        "falcon": ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    }

    return module_map.get(model_type.lower(), module_map["llama"])
