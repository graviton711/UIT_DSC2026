from __future__ import annotations

from pathlib import Path

from legal.generation.pipeline import load_qa_examples
from legal.prompts import render_prompt
from legal.utils.io import write_jsonl


def prepare_sft_records(input_path: str | Path, output_path: str | Path) -> int:
    examples = load_qa_examples(input_path, require_answers=True)
    records = [
        {
            "question_id": example.question_id,
            "prompt": render_prompt("instruction", question=example.question),
            "answer": example.answer,
        }
        for example in examples
    ]
    write_jsonl(output_path, records)
    return len(records)


def train_generator(
    input_path: str | Path,
    output_dir: str | Path,
    base_model: str,
    epochs: float = 2.0,
    max_length: int = 2048,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 16,
    resume: bool = False,
    save_steps: int | None = None,
    save_total_limit: int = 2,
) -> None:
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForSeq2Seq,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError("Cài extra ML bằng: uv sync --extra ml") from exc

    examples = load_qa_examples(input_path, require_answers=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        trust_remote_code=True,
        torch_dtype="auto" if torch.cuda.is_available() else None,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    rows = [
        {"prompt": render_prompt("instruction", question=example.question), "answer": example.answer}
        for example in examples
    ]
    dataset = Dataset.from_list(rows)

    def tokenize_row(row):
        prompt_ids = tokenizer(row["prompt"], add_special_tokens=True)["input_ids"]
        answer_ids = tokenizer(
            row["answer"] + (tokenizer.eos_token or ""), add_special_tokens=False
        )["input_ids"]
        input_ids = (prompt_ids + answer_ids)[:max_length]
        prompt_length = min(len(prompt_ids), len(input_ids))
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [-100] * prompt_length + input_ids[prompt_length:],
        }

    tokenized = dataset.map(tokenize_row, remove_columns=dataset.column_names)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    if save_steps:
        save_args = {"save_strategy": "steps", "save_steps": int(save_steps)}
    else:
        save_args = {"save_strategy": "epoch"}
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=2e-4,
        warmup_ratio=0.05,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        fp16=bool(torch.cuda.is_available() and not bf16),
        bf16=bf16,
        logging_steps=10,
        save_total_limit=save_total_limit,
        report_to="none",
        seed=2026,
        **save_args,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=tokenized,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=model, padding=True, pad_to_multiple_of=8
        ),
    )
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
