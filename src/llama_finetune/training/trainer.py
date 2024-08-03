"""Llama trainer with SFTTrainer wrapper."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
from datasets import Dataset
from loguru import logger
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

from .qlora_config import (
    create_quantization_config,
    create_qlora_config,
    count_parameters,
    QLoRAConfig,
)


@dataclass
class TrainingConfig:
    """Training configuration."""

    output_dir: str = "outputs"
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    num_train_epochs: int = 3
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    max_seq_length: int = 2048
    fp16: bool = False
    bf16: bool = True
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    save_total_limit: int = 3
    optim: str = "paged_adamw_32bit"
    gradient_checkpointing: bool = True
    group_by_length: bool = True
    report_to: str = "none"


class LlamaTrainer:
    """Trainer for Llama fine-tuning with QLoRA."""

    def __init__(
        self,
        model_name: str,
        qlora_config: Optional[QLoRAConfig] = None,
        training_config: Optional[TrainingConfig] = None,
        use_flash_attention: bool = False,
    ):
        """Initialize trainer.

        Args:
            model_name: HuggingFace model name or path.
            qlora_config: QLoRA configuration.
            training_config: Training configuration.
            use_flash_attention: Use Flash Attention 2.
        """
        self.model_name = model_name
        self.qlora_config = qlora_config or QLoRAConfig()
        self.training_config = training_config or TrainingConfig()
        self.use_flash_attention = use_flash_attention

        self.model = None
        self.tokenizer = None
        self.trainer = None

    def setup(self) -> None:
        """Load and prepare model for training."""
        logger.info(f"Loading model: {self.model_name}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )

        # Set padding token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Load model with quantization
        quantization_config = create_quantization_config(self.qlora_config)

        model_kwargs = {
            "quantization_config": quantization_config,
            "device_map": "auto",
            "trust_remote_code": True,
        }

        if self.use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            **model_kwargs,
        )

        # Prepare for k-bit training
        self.model = prepare_model_for_kbit_training(
            self.model,
            use_gradient_checkpointing=self.training_config.gradient_checkpointing,
        )

        # Apply LoRA
        lora_config = create_qlora_config(self.qlora_config)
        self.model = get_peft_model(self.model, lora_config)

        # Log parameter counts
        params = count_parameters(self.model)
        logger.info(f"Trainable parameters: {params['trainable']:,} ({params['trainable_percent']:.2f}%)")
        logger.info(f"Total parameters: {params['total']:,}")

    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        formatting_func: Optional[callable] = None,
        callbacks: Optional[List] = None,
    ) -> Dict[str, Any]:
        """Train the model.

        Args:
            train_dataset: Training dataset.
            eval_dataset: Evaluation dataset.
            formatting_func: Function to format examples.
            callbacks: Training callbacks.

        Returns:
            Training metrics.
        """
        if self.model is None:
            self.setup()

        # Create training arguments
        training_args = TrainingArguments(
            output_dir=self.training_config.output_dir,
            per_device_train_batch_size=self.training_config.per_device_train_batch_size,
            per_device_eval_batch_size=self.training_config.per_device_eval_batch_size,
            gradient_accumulation_steps=self.training_config.gradient_accumulation_steps,
            learning_rate=self.training_config.learning_rate,
            num_train_epochs=self.training_config.num_train_epochs,
            warmup_ratio=self.training_config.warmup_ratio,
            lr_scheduler_type=self.training_config.lr_scheduler_type,
            fp16=self.training_config.fp16,
            bf16=self.training_config.bf16,
            logging_steps=self.training_config.logging_steps,
            save_steps=self.training_config.save_steps,
            eval_steps=self.training_config.eval_steps if eval_dataset else None,
            evaluation_strategy="steps" if eval_dataset else "no",
            save_total_limit=self.training_config.save_total_limit,
            optim=self.training_config.optim,
            gradient_checkpointing=self.training_config.gradient_checkpointing,
            group_by_length=self.training_config.group_by_length,
            report_to=self.training_config.report_to,
        )

        # Create SFT trainer
        self.trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            args=training_args,
            max_seq_length=self.training_config.max_seq_length,
            formatting_func=formatting_func,
            callbacks=callbacks,
        )

        logger.info("Starting training...")
        train_result = self.trainer.train()

        # Save final model
        self.trainer.save_model()
        logger.info(f"Model saved to {self.training_config.output_dir}")

        return train_result.metrics

    def save_model(self, output_dir: Optional[str] = None) -> None:
        """Save the trained model.

        Args:
            output_dir: Output directory. Uses config if not provided.
        """
        output_dir = output_dir or self.training_config.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        if self.trainer:
            self.trainer.save_model(output_dir)
        elif self.model:
            self.model.save_pretrained(output_dir)
            self.tokenizer.save_pretrained(output_dir)

        logger.info(f"Model saved to {output_dir}")
