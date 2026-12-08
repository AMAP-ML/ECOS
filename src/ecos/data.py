from __future__ import annotations

import json
import re
from pathlib import Path
from string import Template
from typing import Any

from datasets import Dataset, load_dataset

TASKS = ("biology", "chemistry", "material", "physics", "tooluse")

SCIKNOW_TEACHER_PROMPT = Template("""
$question

Below is a reference solution with the correct final answer:
$output_text

Use the reference as privileged information. Produce a response in the required format.
The final <answer> must match the reference answer.
""")

SCIKNOW_TEACHER_PROMPT_ANSWER_ONLY = Template("""
$question

The correct answer is: $answer

Use this as privileged information. Produce a response in the required format.
The final <answer> must be exactly: $answer
""")

TOOLUSE_TEACHER_PROMPT = Template(
    "$orig_content\n\nReference demonstration:\n$output_text\n\n"
    "Explain your choice of tool and give the requested call."
)

SCIKNOW_YESNO_SYSTEM_PROMPT = """\
Given a true-or-false science question, answer Yes or No.

Respond exactly in the following format:

<reasoning>
...
</reasoning>
<answer>
LABEL
</answer>

LABEL must be exactly one of: Yes, No.
Do not output option letters. Do not output anything after </answer>."""


def task_dir(data_root: str | Path, task: str) -> Path:
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    name = "tooluse" if task == "tooluse" else f"sciknow_{task}"
    return Path(data_root) / name


def split_path(data_root: str | Path, task: str, split: str) -> Path:
    path = task_dir(data_root, task) / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See data/README.md for the split format and examples.")
    return path


def normalize_sciknow_question(raw_content: str) -> str:
    text = str(raw_content or "").strip()
    match = re.search(r"\bQuestion\s*:", text, flags=re.IGNORECASE)
    if match and text[: match.start()].lower().lstrip().startswith("given a question"):
        text = text[match.start() :].strip()
    return text


def _answer_labels(question: str = "", answer: str | None = None) -> tuple[str, ...]:
    answer = str(answer or "").strip()
    lower = str(question or "").lower()
    if answer.lower() in {"yes", "no"} or "true or false" in lower or 'answer should be "yes"' in lower:
        return ("Yes", "No")
    labels = []
    for match in re.finditer(r"(?m)^\s*([A-D])\s*[\.:]", str(question or "")):
        label = match.group(1).upper()
        if label not in labels:
            labels.append(label)
    if labels:
        return tuple(label for label in ("A", "B", "C", "D") if label in labels)
    return ("A", "B", "C", "D")


def sciknow_system_prompt(question: str = "", answer: str | None = None) -> str:
    labels = _answer_labels(question, answer)
    if labels == ("Yes", "No"):
        return SCIKNOW_YESNO_SYSTEM_PROMPT
    return f"""\
Given a science question with multiple-choice options, choose the correct option.

Respond exactly in the following format:

<reasoning>
...
</reasoning>
<answer>
LABEL
</answer>

LABEL must be exactly one of: {", ".join(labels)}.
Do not output the option text. Do not output anything after </answer>."""


def sciknow_messages(question: str = "", answer: str | None = None) -> list[dict[str, str]]:
    question = normalize_sciknow_question(question)
    return [
        {"role": "system", "content": sciknow_system_prompt(question, answer)},
        {"role": "user", "content": question},
    ]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _extract_answer(output_text: str) -> str:
    if isinstance(output_text, str) and "<answer>" in output_text:
        return output_text.split("<answer>")[-1].split("</answer>")[0].strip()
    return ""


def _load_sciknow_train(task: str, data_root: str | Path, seed: int) -> Dataset:
    records = []
    for row in _read_jsonl(split_path(data_root, task, "train")):
        answer = str(row.get("answer", "") or "").strip() or _extract_answer(row.get("output_text", ""))
        if not answer:
            continue
        row["answer"] = answer
        records.append(row)
    dataset = Dataset.from_list(records)

    def format_example(example: dict[str, Any], idx: int) -> dict[str, Any]:
        messages = example.get("messages") or example.get("prompt")
        question = normalize_sciknow_question(messages[-1]["content"])
        output_text = example.get("output_text") or ""
        answer = example.get("answer") or _extract_answer(output_text)
        student_messages = sciknow_messages(question, answer)
        if output_text:
            teacher_user = SCIKNOW_TEACHER_PROMPT.substitute(question=question, output_text=output_text)
        else:
            teacher_user = SCIKNOW_TEACHER_PROMPT_ANSWER_ONLY.substitute(question=question, answer=answer)
        return {
            "prompt": student_messages,
            "teacher_prompt": [student_messages[0], {"role": "user", "content": teacher_user}],
            "example_id": str(example.get("id", idx)),
            "answer": answer,
        }

    dataset = dataset.map(
        format_example, with_indices=True, remove_columns=dataset.column_names, load_from_cache_file=False
    )
    return dataset.shuffle(seed=seed)


def _load_tooluse_train(data_root: str | Path, seed: int) -> Dataset:
    path = split_path(data_root, "tooluse", "train")
    dataset = load_dataset("json", data_files=str(path), split="train")
    template_path = path.with_name("teacher_prompt.txt")
    template = Template(template_path.read_text(encoding="utf-8")) if template_path.is_file() else TOOLUSE_TEACHER_PROMPT

    def format_example(example: dict[str, Any], idx: int) -> dict[str, Any]:
        prompt = example["prompt"]
        reference = "\n".join(example.get("golden_response") or [])
        teacher_user = template.substitute(orig_content=prompt, output_text=reference)
        return {
            "prompt": [{"role": "user", "content": prompt}],
            "teacher_prompt": [{"role": "user", "content": teacher_user}],
            "example_id": str(idx),
            "answer": json.dumps(example.get("golden_answer"), ensure_ascii=False),
        }

    dataset = dataset.map(
        format_example, with_indices=True, remove_columns=dataset.column_names, load_from_cache_file=False
    )
    return dataset.shuffle(seed=seed)


def load_train_dataset(task: str, data_root: str | Path, seed: int) -> Dataset:
    if task == "tooluse":
        return _load_tooluse_train(data_root, seed)
    return _load_sciknow_train(task, data_root, seed)


def load_test_examples(task: str, data_root: str | Path) -> list[dict[str, Any]]:
    rows = _read_jsonl(split_path(data_root, task, "test"))
    if task == "tooluse":
        return [
            {"messages": [{"role": "user", "content": row["prompt"]}], "answer": row["golden_answer"], "question": row["prompt"]}
            for row in rows
        ]
    examples = []
    for row in rows:
        answer = str(row.get("answer", "") or "").strip()
        if not answer:
            continue
        messages = row.get("messages") or row.get("prompt")
        if isinstance(messages, list) and messages and isinstance(messages[-1], dict):
            question = normalize_sciknow_question(messages[-1].get("content", ""))
        else:
            question = normalize_sciknow_question(str(messages or ""))
        examples.append({"messages": sciknow_messages(question, answer), "answer": answer, "question": question})
    return examples
