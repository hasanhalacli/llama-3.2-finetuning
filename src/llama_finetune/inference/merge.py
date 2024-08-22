"""Merge LoRA weights into base model."""

from pathlib import Path
from typing import Optional

import torch
from loguru import logger
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_lora_weights(
    base_model_path: str,
    adapter_path: str,
    output_path: str,
    device_map: str = "auto",
    torch_dtype: Optional[torch.dtype] = None,
    push_to_hub: bool = False,
    hub_repo_id: Optional[str] = None,
) -> None:
    """Merge LoRA adapter weights into base model.

    Args:
        base_model_path: Path or name of base model.
        adapter_path: Path to LoRA adapter.
        output_path: Path to save merged model.
        device_map: Device map for loading.
        torch_dtype: Torch dtype for model.
        push_to_hub: Push merged model to HuggingFace Hub.
        hub_repo_id: Repository ID for Hub.
    """
    logger.info(f"Loading base model: {base_model_path}")

    # Determine dtype
    if torch_dtype is None:
        torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    logger.info(f"Loading adapter: {adapter_path}")

    # Load adapter
    model = PeftModel.from_pretrained(
        model,
        adapter_path,
        torch_dtype=torch_dtype,
    )

    logger.info("Merging weights...")

    # Merge and unload
    model = model.merge_and_unload()

    # Save merged model
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving merged model to: {output_path}")
    model.save_pretrained(output_path, safe_serialization=True)

    # Save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)

    logger.info("Merge complete!")

    # Push to hub if requested
    if push_to_hub and hub_repo_id:
        logger.info(f"Pushing to Hub: {hub_repo_id}")
        model.push_to_hub(hub_repo_id, safe_serialization=True)
        tokenizer.push_to_hub(hub_repo_id)


def save_merged_model(
    model,
    tokenizer,
    output_path: str,
    safe_serialization: bool = True,
) -> None:
    """Save a merged model and tokenizer.

    Args:
        model: Merged model.
        tokenizer: Tokenizer.
        output_path: Output directory.
        safe_serialization: Use safetensors format.
    """
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_path, safe_serialization=safe_serialization)
    tokenizer.save_pretrained(output_path)

    logger.info(f"Model saved to: {output_path}")


def convert_to_gguf(
    model_path: str,
    output_path: str,
    quantization: str = "q4_k_m",
) -> None:
    """Convert model to GGUF format for llama.cpp.

    Note: Requires llama.cpp to be installed.

    Args:
        model_path: Path to merged model.
        output_path: Output GGUF file path.
        quantization: Quantization type (q4_k_m, q5_k_m, q8_0, etc.).
    """
    import subprocess

    logger.info(f"Converting to GGUF with {quantization} quantization...")

    # This requires llama.cpp's convert.py script
    cmd = [
        "python", "llama.cpp/convert.py",
        model_path,
        "--outtype", quantization,
        "--outfile", output_path,
    ]

    try:
        subprocess.run(cmd, check=True)
        logger.info(f"GGUF saved to: {output_path}")
    except FileNotFoundError:
        logger.error("llama.cpp not found. Please install it first.")
        raise
