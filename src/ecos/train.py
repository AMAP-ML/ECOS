from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from ecos import METHODS
from ecos.data import TASKS, load_train_dataset
from ecos.utils import disable_thinking, stop_token_ids

if TYPE_CHECKING:
    from ecos.distil_config import DistilConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-policy self-distillation with OPSD, ExOPSD or ECOS.")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--model", required=True, help="Hugging Face model id or local path.")
    parser.add_argument("--model_key", default=None, help="Row of the settings table, e.g. qwen3-1.7b.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--settings", default=str(REPO_ROOT / "configs" / "paper.yaml"))
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--data_root", help="Directory containing the prepared task splits.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    model_key = (args.model_key or Path(str(args.model).rstrip("/")).name).lower()
    if args.settings and Path(args.settings).exists():
        with open(args.settings, encoding="utf-8") as f:
            table = yaml.safe_load(f) or {}
        config.update(table.get(args.method, {}).get(model_key, {}).get(args.task, {}))
    for item in args.overrides:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        config[key.strip()] = yaml.safe_load(value)
    config.update(method=args.method, task=args.task, model=args.model, model_key=model_key, seed=args.seed)
    if args.output_dir is None:
        args.output_dir = str(Path(config.get("output_root", "outputs")) / args.method / model_key / args.task / f"seed{args.seed}")
    config["output_dir"] = args.output_dir
    data_root = Path(args.data_root or config.get("data_root", "data"))
    config["data_root"] = str(data_root if data_root.is_absolute() else REPO_ROOT / data_root)
    deepspeed = config.get("deepspeed")
    if deepspeed and not Path(deepspeed).is_absolute():
        config["deepspeed"] = str(REPO_ROOT / deepspeed)
    return config


def build_training_args(config: dict[str, Any], generation_kwargs: dict[str, Any]) -> DistilConfig:
    from ecos.distil_config import DistilConfig

    training_args = DistilConfig(
        output_dir=config["output_dir"],
        seed=int(config["seed"]),
        learning_rate=float(config["learning_rate"]),
        num_train_epochs=float(config["num_train_epochs"]),
        max_steps=int(config.get("max_steps", -1)),
        warmup_ratio=float(config.get("warmup_ratio", 0.1)),
        lr_scheduler_type=str(config.get("lr_scheduler_type", "cosine")),
        max_grad_norm=float(config.get("max_grad_norm", 1.0)),
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
        use_cpu=bool(config.get("use_cpu", False)),
        bf16=bool(config.get("bf16", True)),
        fp16=False,
        deepspeed=config.get("deepspeed") or None,
        logging_steps=int(config.get("logging_steps", 1)),
        save_steps=int(config.get("save_steps", 100)),
        save_total_limit=config.get("save_total_limit"),
        report_to=config.get("report_to", "none"),
        max_prompt_length=int(config["max_prompt_length"]),
        max_completion_length=int(config["max_completion_length"]),
        temperature=float(config.get("temperature", 1.0)),
        top_p=float(config.get("top_p", 1.0)),
        top_k=config.get("top_k"),
        min_p=config.get("min_p"),
        repetition_penalty=float(config.get("repetition_penalty", 1.0)),
        num_generations=1,
        num_iterations=1,
        alpha=0.0,
        num_loss_tokens_to_skip=int(config.get("num_loss_tokens_to_skip", 3)),
        mask_truncated_completions=False,
        sync_ref_model=bool(config.get("sync_ref_model", True)),
        ref_model_sync_steps=int(config.get("ref_model_sync_steps", 1)),
        ref_model_mixup_alpha=float(config.get("ref_model_mixup_alpha", 0.01)),
        use_vllm=bool(config.get("use_vllm", True)),
        vllm_mode=str(config.get("vllm_mode", "colocate")),
        vllm_tensor_parallel_size=int(config.get("vllm_tensor_parallel_size", 1)),
        vllm_gpu_memory_utilization=float(config.get("vllm_gpu_memory_utilization", 0.25)),
        vllm_enable_sleep_mode=bool(config.get("vllm_enable_sleep_mode", True)),
        vllm_enforce_eager=bool(config.get("vllm_enforce_eager", False)),
        vllm_max_num_batched_tokens=int(config.get("vllm_max_num_batched_tokens", 4096)),
        vllm_max_model_len=config.get("vllm_max_model_len"),
        vllm_importance_sampling_correction=False,
        generation_kwargs=generation_kwargs,
        log_completions=False,
    )
    if config.get("save_strategy"):
        from transformers.trainer_utils import SaveStrategy

        training_args.save_strategy = SaveStrategy(str(config["save_strategy"]))
    training_args.overwrite_output_dir = True
    return training_args


def main() -> None:
    args = parse_args()
    config = resolve_config(args)
    dataset = load_train_dataset(config["task"], config["data_root"], seed=int(config["seed"]))
    output_dir = Path(config["output_dir"])

    if args.dry_run:
        print(json.dumps({"config": config, "num_examples": len(dataset), "columns": dataset.column_names}, indent=2))
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ecos.trainer import ECOSTrainer

    output_dir.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        (output_dir / "run_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    model_kwargs = {"torch_dtype": "auto", "attn_implementation": config.get("attn_implementation", "flash_attention_2")}
    model = AutoModelForCausalLM.from_pretrained(config["model"], **model_kwargs)
    ref_model = AutoModelForCausalLM.from_pretrained(config["model"], **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    disable_thinking(tokenizer)

    generation_kwargs = dict(config.get("generation_kwargs") or {})
    if config.get("use_vllm", True):
        stops = stop_token_ids(
            getattr(model.generation_config, "eos_token_id", None), tokenizer.eos_token_id, tokenizer.pad_token_id
        )
        if stops:
            generation_kwargs.setdefault("stop_token_ids", stops)

    trainer = ECOSTrainer(
        model=model,
        ref_model=ref_model,
        args=build_training_args(config, generation_kwargs),
        train_dataset=dataset,
        processing_class=tokenizer,
        method=config["method"],
        omega=float(config.get("omega", 0.0)),
        flux_variant=str(config.get("flux_variant", "full")),
        calibration=str(config.get("calibration", "tilt")),
    )
    trainer.train()

    if config.get("fast_exit", True):
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
