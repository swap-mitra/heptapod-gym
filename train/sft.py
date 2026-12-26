"""SFT on the runs train/sft_data.py collected, continuing a LoRA adapter.

    uv run --group train python train/sft.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter runs/grpo/checkpoint-275 --data sft.jsonl

Loss on the model's own turns only: the prompt, the tool replies and the turn headers are context.
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from torch.nn.functional import cross_entropy
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers.integrations import sdpa_attention


def encode(tokenizer, messages: list[dict], tools: list[dict]) -> dict[str, list[int]]:
    """The run as the model saw it, with labels only where the model was writing."""
    def ids(upto: int, prompt: bool) -> list[int]:
        return tokenizer.apply_chat_template(messages[:upto], tools=tools, add_generation_prompt=prompt, tokenize=True, return_dict=False)

    tokens = ids(len(messages), False)
    labels = [-100] * len(tokens)
    for i, message in enumerate(messages):
        if message["role"] == "assistant":
            start, end = len(ids(i, True)), len(ids(i + 1, False)) - 1  # the template ends a turn with a newline the model never writes
            labels[start:end] = tokens[start:end]
    return {"input_ids": tokens, "labels": labels}


class TurnTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Score only the positions that predict a label. Logits for a whole 8,000-token run would not fit on a T4.
        labels = inputs.pop("labels")[0]
        at = (labels != -100).nonzero().squeeze(1)
        outputs = model(**inputs, logits_to_keep=at - 1)
        loss = cross_entropy(outputs.logits[0].float(), labels[at], reduction="sum") / (len(at) if num_items_in_batch is None else num_items_in_batch)
        return (loss, outputs) if return_outputs else loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path, required=True, help="the LoRA checkpoint to continue from")
    parser.add_argument("--data", type=Path, required=True, help="JSONL from train/sft_data.py")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--grad-accum", type=int, default=4, help="runs per step; one at a time goes through the model")
    parser.add_argument("--max-length", type=int, default=8192, help="leave out runs with more tokens than this")
    parser.add_argument("--output-dir", default="runs/sft")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    examples = [encode(tokenizer, row["messages"], row["tools"]) for row in rows]
    kept = [e for e in examples if len(e["input_ids"]) <= args.max_length]
    print(f"{len(kept)} of {len(rows)} runs fit in {args.max_length} tokens", flush=True)

    # The same precision and attention choices as train/grpo.py, for the same reasons.
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    fp16 = cuda and not bf16
    if fp16:
        sdpa_attention.use_gqa_in_sdpa = lambda *args: False

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16 if fp16 else torch.bfloat16)
    model.enable_input_require_grads()  # gradient checkpointing needs a gradient at the frozen embeddings
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    trainer = TurnTrainer(
        model=model,
        train_dataset=kept,
        data_collator=lambda batch: {k: torch.tensor([row[k] for row in batch]) for k in batch[0]},
        processing_class=tokenizer,
        args=TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            gradient_checkpointing=True,
            save_strategy="epoch",
            logging_steps=1,
            report_to="none",
            remove_unused_columns=False,
            bf16=bf16,
            fp16=fp16,
            use_cpu=not cuda,
        ),
    )
    trainer.train()


if __name__ == "__main__":
    main()
