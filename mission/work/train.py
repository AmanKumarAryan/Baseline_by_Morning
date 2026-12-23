#!/usr/bin/env python3
"""
work/train.py: QLoRA training script honoring config and requirements.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path


def validate_path(p: Path | str | None) -> Path | None:
    if p is None:
        return None
    resolved = Path(p).resolve()
    allowed_roots = [
        Path(__file__).resolve().parent.parent,
        Path("/content").resolve(),
        Path(tempfile.gettempdir()).resolve(),
        Path("/tmp").resolve(),
    ]
    if not any(resolved.is_relative_to(root) for root in allowed_roots):
        raise ValueError(f"Path outside allowed directories (mission folder or /content): {p}")
    return resolved

# Ensure lib in path for latest_checkpoint
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
from lib import ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA training script.")
    parser.add_argument("--config", required=True, type=Path, help="Path to train config json")
    parser.add_argument("--train", required=True, type=Path, help="Path to clean training jsonl")
    parser.add_argument("--eval", required=True, type=Path, help="Path to eval jsonl")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for checkpoints and logs")
    parser.add_argument("--resume-from", default="none", help="Resume from auto, none, or checkpoint path")
    parser.add_argument("--heartbeat", type=Path, help="Path to heartbeat json file")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved settings and exit without importing torch")
    args = parser.parse_args()

    if args.config:
        args.config = validate_path(args.config)
    if args.train:
        args.train = validate_path(args.train)
    if args.eval:
        args.eval = validate_path(args.eval)
    if args.output_dir:
        args.output_dir = validate_path(args.output_dir)
    if args.heartbeat:
        args.heartbeat = validate_path(args.heartbeat)
    if args.resume_from and args.resume_from not in ("auto", "none"):
        validate_path(args.resume_from)

    config_path: Path = args.config
    config = {}
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))

    # Resolve resume-from
    resume_from_arg = args.resume_from
    resolved_resume_from = None
    if resume_from_arg == "auto":
        resolved_resume_from = ckpt.latest_checkpoint(str(args.output_dir))
    elif resume_from_arg == "none":
        resolved_resume_from = None
    else:
        resolved_resume_from = resume_from_arg if resume_from_arg else None

    resolved_settings = {
        **config,
        "train_data": str(args.train),
        "eval_data": str(args.eval),
        "output_dir": str(args.output_dir),
        "resume_from": resolved_resume_from,
        "heartbeat": str(args.heartbeat) if args.heartbeat else None,
    }

    if args.dry_run:
        print(json.dumps(resolved_settings))
        return

    # Real training path: heavy imports inside function
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
        Trainer,
        TrainerCallback
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    
    from work.heartbeat import write_heartbeat

    base_model_name = config.get("base_model", "Qwen/Qwen3-4B-Instruct-2507")
    load_in_4bit = config.get("load_in_4bit", True)
    lora_r = config.get("lora_r", 16)
    lora_alpha = config.get("lora_alpha", 32)
    lora_dropout = config.get("lora_dropout", 0.05)
    lora_target_modules = config.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
    max_seq_len = config.get("max_seq_len", None)
    per_device_train_batch_size = config.get("per_device_train_batch_size", 16)
    gradient_accumulation_steps = config.get("gradient_accumulation_steps", 1)
    learning_rate = config.get("learning_rate", 0.002)
    num_train_epochs = config.get("num_train_epochs", 2)
    warmup_ratio = config.get("warmup_ratio", 0.03)
    lr_scheduler_type = config.get("lr_scheduler_type", "cosine")
    
    # Handle bf16 vs fp16 for T4 / GPU compatibility
    use_bf16 = config.get("bf16", False)
    use_fp16 = config.get("fp16", True)
    if use_bf16 and not torch.cuda.is_bf16_supported():
        print("Warning: bf16 requested but not supported by GPU; switching to fp16.", file=sys.stderr)
        use_bf16 = False
        use_fp16 = True

    gradient_checkpointing = config.get("gradient_checkpointing", True)
    logging_steps = config.get("logging_steps", 10)
    eval_steps = config.get("eval_steps", 50)
    save_steps = config.get("save_steps", 50)
    save_total_limit = config.get("save_total_limit", None)
    seed = config.get("seed", 42)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load datasets
    def load_jsonl_dataset(path: Path) -> list[dict]:
        path = validate_path(path)
        rows = []
        if path and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except Exception:
                        pass
        return rows

    raw_train_rows = load_jsonl_dataset(args.train)
    raw_eval_rows = load_jsonl_dataset(args.eval)

    # Format training examples:
    # User turn: customer message (instruction)
    # Assistant turn: JSON object built from category, intent, response (as reply)
    # Compute loss on assistant turn only.
    def prepare_example(row):
        instruction = row.get("instruction", "")
        category = row.get("category", "")
        intent = row.get("intent", "")
        response = row.get("response", "")
        
        assistant_dict = {
            "category": category,
            "intent": intent,
            "reply": response
        }
        assistant_json = json.dumps(assistant_dict, ensure_ascii=False)

        messages = [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": assistant_json}
        ]
        
        # Apply chat template
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        return {"text": full_text, "instruction": instruction, "assistant": assistant_json}

    train_data_formatted = [prepare_example(r) for r in raw_train_rows]
    eval_data_formatted = [prepare_example(r) for r in raw_eval_rows]

    train_dataset = Dataset.from_list(train_data_formatted)
    eval_dataset = Dataset.from_list(eval_data_formatted)

    def tokenize_function(examples):
        # We want to tokenize full text and mask out the user turn so loss is computed on assistant turn only.
        # Alternatively, using DataCollatorForCompletionOnlyLM or custom labels masking.
        # Let's tokenize texts and construct labels where prompt tokens are set to -100.
        input_ids_list = []
        labels_list = []
        attention_mask_list = []

        for text, instruction, assistant in zip(examples["text"], examples["instruction"], examples["assistant"]):
            # Build prompt-only template to find where assistant starts
            prompt_messages = [{"role": "user", "content": instruction}]
            prompt_text = tokenizer.apply_chat_template(
                prompt_messages,
                tokenize=False,
                add_generation_prompt=True
            )

            prompt_enc = tokenizer(prompt_text, add_special_tokens=False)
            full_enc = tokenizer(text, add_special_tokens=False)

            p_ids = prompt_enc["input_ids"]
            f_ids = full_enc["input_ids"]

            # Truncate if max_seq_len specified
            if max_seq_len is not None and len(f_ids) > max_seq_len:
                f_ids = f_ids[:max_seq_len]

            labels = list(f_ids)
            # Mask out prompt tokens
            prompt_len = len(p_ids)
            for i in range(min(prompt_len, len(labels))):
                labels[i] = -100

            input_ids_list.append(f_ids)
            labels_list.append(labels)
            attention_mask_list.append([1] * len(f_ids))

        return {
            "input_ids": input_ids_list,
            "attention_mask": attention_mask_list,
            "labels": labels_list
        }

    tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=train_dataset.column_names)
    tokenized_eval = eval_dataset.map(tokenize_function, batched=True, remove_columns=eval_dataset.column_names)

    from transformers import DataCollatorForSeq2Seq
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8, return_tensors="pt")

    # Quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        bnb_4bit_compute_dtype=torch.float16 if use_fp16 else torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )

    model = prepare_model_for_kbit_training(model)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()

    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_target_modules,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, peft_config)

    import math
    num_update_steps_per_epoch = math.ceil(len(tokenized_train) / (per_device_train_batch_size * gradient_accumulation_steps))
    max_steps = int(num_train_epochs * num_update_steps_per_epoch)
    warmup_steps = math.ceil(warmup_ratio * max_steps)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        warmup_steps=warmup_steps,
        lr_scheduler_type=lr_scheduler_type,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=gradient_checkpointing,
        logging_steps=logging_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        load_best_model_at_end=False,
        seed=seed,
        report_to=[]
    )

    # Heartbeat callback
    class HeartbeatCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and args.heartbeat_file:
                step = state.global_step
                loss = logs.get("loss", logs.get("eval_loss", 0.0))
                lr = logs.get("learning_rate", 0.0)
                epoch = state.epoch
                # GPU memory estimation in GB
                gpu_mem_gb = 0.0
                if torch.cuda.is_available():
                    gpu_mem_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                write_heartbeat(
                    args.heartbeat_file,
                    step=step,
                    loss=loss,
                    learning_rate=lr,
                    epoch=epoch,
                    gpu_mem_gb=round(gpu_mem_gb, 2)
                )

    # Attach heartbeat file to training args so callback can access it
    training_args.heartbeat_file = str(args.heartbeat) if args.heartbeat else None

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        callbacks=[HeartbeatCallback()] if args.heartbeat else []
    )

    trainer.train(resume_from_checkpoint=resolved_resume_from)

    # Save final adapter
    trainer.save_model(str(args.output_dir / "final_adapter"))
    print(f"Training complete. Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
