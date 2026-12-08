from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecos.data import TASKS, load_test_examples
from ecos.metrics import sciknow_correct, tooluse_correct
from ecos.utils import disable_thinking, stop_token_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint with greedy vLLM decoding.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--tp_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    parser.add_argument("--max_num_batched_tokens", type=int, default=1024)
    parser.add_argument("--enforce_eager", action="store_true")
    parser.add_argument("--save_details", action="store_true", help="Write prompts, references, and responses locally.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    disable_thinking(tokenizer)
    examples = load_test_examples(args.task, args.data_root)
    prompts = [
        tokenizer.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True) for ex in examples
    ]

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tp_size,
        dtype="bfloat16",
        max_model_len=4096 if args.task == "tooluse" else 8192,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enforce_eager=args.enforce_eager,
        trust_remote_code=False,
    )
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        stop_token_ids=stop_token_ids(tokenizer.eos_token_id, tokenizer.pad_token_id) or None,
    )
    outputs = llm.generate(prompts, sampling)

    details = []
    num_correct = 0
    for ex, out in zip(examples, outputs):
        response = out.outputs[0].text
        if args.task == "tooluse":
            correct = tooluse_correct(response, ex["answer"])
        else:
            correct = sciknow_correct(response, ex["answer"])
        num_correct += int(correct)
        if args.save_details:
            details.append({
                "question": ex["question"],
                "answer": ex["answer"],
                "response": response,
                "correct": bool(correct),
                "finish_reason": getattr(out.outputs[0], "finish_reason", None),
            })

    num_total = len(outputs)
    if num_total != len(examples):
        raise RuntimeError(f"Received {num_total} predictions for {len(examples)} examples.")
    result = {
        "task": args.task,
        "accuracy": num_correct / max(num_total, 1),
        "num_correct": num_correct,
        "num_total": num_total,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if args.save_details:
        (output_dir / "eval_details.json").write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
