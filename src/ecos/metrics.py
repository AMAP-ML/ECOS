from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

_ACTION_RE = re.compile(r"Action:\s*([^\r\n]+)")
_ACTION_INPUT_RE = re.compile(r"Action Input:\s*", re.IGNORECASE)
_JSON_DECODER = json.JSONDecoder()


def extract_choice(text: str) -> str:
    def normalize(candidate: str) -> str:
        candidate = candidate.strip().strip("`\"' .,:;")
        if not candidate:
            return ""
        if re.fullmatch(r"[A-Da-d]", candidate):
            return candidate.upper()
        yes_no = re.fullmatch(r"(yes|no)", candidate, flags=re.IGNORECASE)
        if yes_no:
            return yes_no.group(1).capitalize()
        option = re.search(r"\b([A-Da-d])\b", candidate)
        if option:
            return option.group(1).upper()
        yes_no = re.search(r"\b(yes|no)\b", candidate, flags=re.IGNORECASE)
        if yes_no:
            return yes_no.group(1).capitalize()
        return candidate

    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return normalize(match.group(1))
    match = re.search(r"[Aa]nswer[\s:]+([A-Da-d]|Yes|No)\b", text)
    if match:
        return normalize(match.group(1))
    match = re.search(r"\b([A-D])\s*$", text.strip())
    if match:
        return match.group(1)
    matches = re.findall(r"\b(Yes|No)\b", text, re.IGNORECASE)
    if matches:
        return matches[-1].capitalize()
    matches = re.findall(r"\b([A-D])\b", text)
    return matches[-1] if matches else ""


def extract_actions(text: str) -> list[str]:
    return [match.strip() for match in _ACTION_RE.findall(text or "")]


def extract_action_inputs(text: str) -> dict[str, Any]:
    combined: dict[str, Any] = {}
    text = text or ""
    for match in _ACTION_INPUT_RE.finditer(text):
        suffix = text[match.end() :].lstrip()
        if suffix.startswith("```"):
            suffix = suffix[3:].lstrip()
            if suffix.lower().startswith("json"):
                suffix = suffix[4:].lstrip()
        try:
            obj, _ = _JSON_DECODER.raw_decode(suffix)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            combined.update(obj)
    return combined


def reference_action_inputs(golden_answer: list[dict[str, Any]]) -> dict[str, Any]:
    combined: dict[str, Any] = {}
    for item in golden_answer or []:
        try:
            obj = json.loads(item.get("Action_Input", ""))
        except Exception:
            continue
        if isinstance(obj, dict):
            combined.update(obj)
    return combined


def tooluse_correct(response: str, golden_answer: list[dict[str, Any]]) -> bool:
    predicted_actions = extract_actions(response)
    predicted_inputs = extract_action_inputs(response)
    reference_actions = [item.get("Action") for item in golden_answer or []]
    return Counter(predicted_actions) == Counter(reference_actions) and predicted_inputs == reference_action_inputs(
        golden_answer
    )


def sciknow_correct(response: str, answer: str) -> bool:
    return extract_choice(response) == str(answer).strip()
