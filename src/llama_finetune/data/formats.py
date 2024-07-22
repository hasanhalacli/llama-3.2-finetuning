"""Data format converters for various instruction formats."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseFormatter(ABC):
    """Base class for data formatters."""

    @abstractmethod
    def format(self, example: Dict[str, Any]) -> str:
        """Format a single example to text.

        Args:
            example: Data example.

        Returns:
            Formatted text string.
        """
        pass

    def format_batch(self, examples: List[Dict[str, Any]]) -> List[str]:
        """Format a batch of examples.

        Args:
            examples: List of data examples.

        Returns:
            List of formatted text strings.
        """
        return [self.format(ex) for ex in examples]


class AlpacaFormatter(BaseFormatter):
    """Formatter for Alpaca instruction format.

    Expected format:
    {
        "instruction": "...",
        "input": "...",  # optional
        "output": "..."
    }
    """

    def __init__(
        self,
        instruction_key: str = "instruction",
        input_key: str = "input",
        output_key: str = "output",
        system_prompt: Optional[str] = None,
    ):
        """Initialize formatter.

        Args:
            instruction_key: Key for instruction field.
            input_key: Key for input field.
            output_key: Key for output field.
            system_prompt: Optional system prompt.
        """
        self.instruction_key = instruction_key
        self.input_key = input_key
        self.output_key = output_key
        self.system_prompt = system_prompt

    def format(self, example: Dict[str, Any]) -> str:
        """Format Alpaca example to text."""
        instruction = example.get(self.instruction_key, "")
        input_text = example.get(self.input_key, "")
        output = example.get(self.output_key, "")

        if input_text:
            prompt = f"""### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}"""
        else:
            prompt = f"""### Instruction:
{instruction}

### Response:
{output}"""

        if self.system_prompt:
            prompt = f"{self.system_prompt}\n\n{prompt}"

        return prompt


class ShareGPTFormatter(BaseFormatter):
    """Formatter for ShareGPT conversation format.

    Expected format:
    {
        "conversations": [
            {"from": "human", "value": "..."},
            {"from": "gpt", "value": "..."}
        ]
    }
    """

    def __init__(
        self,
        conversations_key: str = "conversations",
        human_key: str = "human",
        gpt_key: str = "gpt",
        system_prompt: Optional[str] = None,
    ):
        """Initialize formatter.

        Args:
            conversations_key: Key for conversations list.
            human_key: Role name for human messages.
            gpt_key: Role name for GPT messages.
            system_prompt: Optional system prompt.
        """
        self.conversations_key = conversations_key
        self.human_key = human_key
        self.gpt_key = gpt_key
        self.system_prompt = system_prompt

    def format(self, example: Dict[str, Any]) -> str:
        """Format ShareGPT example to text."""
        conversations = example.get(self.conversations_key, [])

        parts = []
        if self.system_prompt:
            parts.append(f"System: {self.system_prompt}")

        for turn in conversations:
            role = turn.get("from", "")
            content = turn.get("value", "")

            if role == self.human_key:
                parts.append(f"User: {content}")
            elif role == self.gpt_key:
                parts.append(f"Assistant: {content}")

        return "\n\n".join(parts)


class ConversationFormatter(BaseFormatter):
    """Formatter for OpenAI-style conversation format.

    Expected format:
    {
        "messages": [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."}
        ]
    }
    """

    def __init__(
        self,
        messages_key: str = "messages",
        apply_chat_template: bool = True,
        tokenizer=None,
    ):
        """Initialize formatter.

        Args:
            messages_key: Key for messages list.
            apply_chat_template: Use tokenizer's chat template.
            tokenizer: Tokenizer with chat template.
        """
        self.messages_key = messages_key
        self.apply_chat_template = apply_chat_template
        self.tokenizer = tokenizer

    def format(self, example: Dict[str, Any]) -> str:
        """Format conversation example to text."""
        messages = example.get(self.messages_key, [])

        if self.apply_chat_template and self.tokenizer is not None:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

        # Fallback to simple formatting
        parts = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "system":
                parts.append(f"System: {content}")
            elif role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")

        return "\n\n".join(parts)


def detect_format(example: Dict[str, Any]) -> str:
    """Detect the format of a data example.

    Args:
        example: Data example.

    Returns:
        Format name: 'alpaca', 'sharegpt', or 'conversation'.
    """
    if "conversations" in example:
        return "sharegpt"
    elif "messages" in example:
        return "conversation"
    elif "instruction" in example:
        return "alpaca"
    else:
        raise ValueError(f"Unknown format. Keys: {list(example.keys())}")


def get_formatter(format_name: str, **kwargs) -> BaseFormatter:
    """Get formatter by name.

    Args:
        format_name: Format name.
        **kwargs: Formatter arguments.

    Returns:
        Formatter instance.
    """
    formatters = {
        "alpaca": AlpacaFormatter,
        "sharegpt": ShareGPTFormatter,
        "conversation": ConversationFormatter,
    }

    if format_name not in formatters:
        raise ValueError(f"Unknown format: {format_name}")

    return formatters[format_name](**kwargs)
