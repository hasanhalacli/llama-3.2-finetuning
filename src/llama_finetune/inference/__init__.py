"""Inference module for generation and LoRA merging."""

from .generate import LlamaGenerator
from .merge import merge_lora_weights, save_merged_model
