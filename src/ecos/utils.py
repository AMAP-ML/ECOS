from __future__ import annotations

from typing import Any


def disable_thinking(tokenizer) -> None:
    template = getattr(tokenizer, "chat_template", None)
    if template and "enable_thinking" in template:
        tokenizer.chat_template = template.replace("enable_thinking is defined and enable_thinking is false", "true")


def stop_token_ids(*values: Any) -> list[int]:
    result: list[int] = []

    def visit(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                visit(item)
            return
        try:
            token_id = int(value)
        except (TypeError, ValueError):
            return
        if token_id >= 0 and token_id not in result:
            result.append(token_id)

    for value in values:
        visit(value)
    return result
