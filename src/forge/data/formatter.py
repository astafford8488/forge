"""Convert raw data to chat/instruction formats for training."""

from __future__ import annotations

from typing import Any

from jinja2 import Template

from forge.config import DataFormat
from forge.utils.logging import get_logger

logger = get_logger(__name__)

Sample = dict[str, Any]


# Built-in format templates
TEMPLATES = {
    DataFormat.ALPACA: """{% if input %}Below is an instruction that describes a task, paired with further context. Write a response that appropriately completes the request.

### Instruction:
{{ instruction }}

### Input:
{{ input }}

### Response:
{{ output }}{% else %}Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{{ instruction }}

### Response:
{{ output }}{% endif %}""",
    DataFormat.CHATML: """{% for message in messages %}<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{% endfor %}""",
    DataFormat.SHAREGPT: """{% for message in conversations %}{{ message.from }}: {{ message.value }}
{% endfor %}""",
}


class DataFormatter:
    """Format training data into model-ready chat templates."""

    def __init__(
        self,
        format_type: DataFormat = DataFormat.CHATML,
        custom_template: str | None = None,
    ) -> None:
        self.format_type = format_type

        if custom_template:
            self.template = Template(custom_template)
        elif format_type in TEMPLATES:
            self.template = Template(TEMPLATES[format_type])
        else:
            raise ValueError(f"Unknown format: {format_type}")

    def format_sample(self, sample: Sample) -> str:
        """Format a single sample using the configured template."""
        normalized = self._normalize_sample(sample)
        return self.template.render(**normalized).strip()

    def format_dataset(self, data: list[Sample]) -> list[dict[str, str]]:
        """Format all samples, returning list of {"text": formatted_text}."""
        formatted = []
        errors = 0

        for i, sample in enumerate(data):
            try:
                text = self.format_sample(sample)
                if text:
                    formatted.append({"text": text})
            except Exception as e:
                errors += 1
                if errors <= 5:
                    logger.warning("Format error", sample_idx=i, error=str(e))

        if errors > 0:
            logger.warning("Total format errors", count=errors, total=len(data))

        return formatted

    def _normalize_sample(self, sample: Sample) -> Sample:
        """Normalize various data formats to a standard structure."""
        # Already has messages (ChatML-ready)
        if "messages" in sample:
            return sample

        # ShareGPT conversations format
        if "conversations" in sample:
            messages = []
            role_map = {"human": "user", "gpt": "assistant", "system": "system"}
            for msg in sample["conversations"]:
                role = role_map.get(msg.get("from", ""), msg.get("from", "user"))
                messages.append({"role": role, "content": msg.get("value", "")})
            return {**sample, "messages": messages}

        # Alpaca format (instruction/input/output)
        if "instruction" in sample:
            messages = []
            if sample.get("system"):
                messages.append({"role": "system", "content": sample["system"]})
            user_content = sample["instruction"]
            if sample.get("input"):
                user_content += f"\n\n{sample['input']}"
            messages.append({"role": "user", "content": user_content})
            messages.append({"role": "assistant", "content": sample.get("output", "")})
            return {**sample, "messages": messages}

        # Simple prompt/completion
        if "prompt" in sample and "completion" in sample:
            return {
                **sample,
                "messages": [
                    {"role": "user", "content": sample["prompt"]},
                    {"role": "assistant", "content": sample["completion"]},
                ],
                "instruction": sample["prompt"],
                "output": sample["completion"],
            }

        return sample

    def validate_sample(self, sample: Sample) -> list[str]:
        """Validate a sample has required fields for the format."""
        issues = []
        normalized = self._normalize_sample(sample)

        if self.format_type == DataFormat.ALPACA:
            if "instruction" not in normalized:
                issues.append("Missing 'instruction' field")
            if "output" not in normalized:
                issues.append("Missing 'output' field")

        elif self.format_type in (DataFormat.CHATML, DataFormat.SHAREGPT):
            messages = normalized.get("messages", normalized.get("conversations", []))
            if not messages:
                issues.append("No messages/conversations found")
            for i, msg in enumerate(messages):
                if "content" not in msg and "value" not in msg:
                    issues.append(f"Message {i} missing content")

        return issues

    def validate_dataset(self, data: list[Sample]) -> dict[str, Any]:
        """Validate entire dataset, return summary of issues."""
        total_issues = 0
        issue_types: dict[str, int] = {}
        valid_count = 0

        for sample in data:
            issues = self.validate_sample(sample)
            if issues:
                total_issues += len(issues)
                for issue in issues:
                    issue_types[issue] = issue_types.get(issue, 0) + 1
            else:
                valid_count += 1

        return {
            "total_samples": len(data),
            "valid_samples": valid_count,
            "invalid_samples": len(data) - valid_count,
            "total_issues": total_issues,
            "issue_types": issue_types,
        }
