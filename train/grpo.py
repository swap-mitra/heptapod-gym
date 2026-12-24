"""GRPO on Heptapod Gym with TRL: one rollout per environment session on a running server.

    uv run server &                                   # or the Docker image
    uv run --group train python train/grpo.py --model Qwen/Qwen3-4B-Instruct-2507 --max-steps 500
    ... --task-file train-tasks.txt                 # only the tasks train/pick_tasks.py kept
    ... --resume runs/grpo/checkpoint-100           # carry on a run that was cut off, same options as before

LoRA, per the training plan. The defaults are starting points to tune on validation, not results.
"""

import argparse
from pathlib import Path

import torch
import transformers.integrations.sdpa_attention as sdpa_attention
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from heptapod_gym.env import MAX_TURNS
from heptapod_gym.trl_env import HeptapodToolEnv, dataset, dataset_of, heptapod_reward


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--server", default="http://localhost:8000", help="a running Heptapod Gym server")
    parser.add_argument("--tasks", type=int, default=3000, help="train tasks, taken in split order")
    parser.add_argument("--task-file", type=Path, help="train on these task ids instead, one per line")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8, help="rollouts per device in one backward pass")
    parser.add_argument("--grad-accum", type=int, default=1, help="backward passes per step; times --batch-size, a multiple of --num-generations")
    parser.add_argument("--max-completion-length", type=int, default=4096, help="tokens over the whole multi-turn rollout")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--use-vllm", action="store_true")
    parser.add_argument("--output-dir", default="runs/grpo")
    parser.add_argument("--save-steps", type=int, default=25, help="steps between checkpoints")
    parser.add_argument("--resume", type=Path, help="a checkpoint-N folder to continue from; --max-steps stays the total")
    args = parser.parse_args()
    if args.resume and not (args.resume / "trainer_state.json").is_file():
        parser.error(f"{args.resume} is not a complete checkpoint")
    rows = dataset_of(args.task_file.read_text(encoding="utf-8").split()) if args.task_file else dataset("train", args.tasks)

    # Real runs use bf16. A T4 only emulates it, so it trains in fp16; without a GPU, only smoke tests of the wiring.
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
    fp16 = cuda and not bf16
    if fp16:
        # These GPUs also lack flash attention, the only kernel that takes the grouped heads transformers passes for
        # unpadded batches. Without it PyTorch builds the full length x length table (4.6 GiB in one rollout, out of
        # memory on a T4). Repeating the heads instead, as transformers does for padded batches, avoids that.
        sdpa_attention.use_gqa_in_sdpa = lambda *args: False

    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=heptapod_reward,
        train_dataset=Dataset.from_list(rows),
        environment_factory=lambda: HeptapodToolEnv(args.server),
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=GRPOConfig(
            output_dir=args.output_dir,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            num_generations=args.num_generations,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            max_completion_length=args.max_completion_length,
            max_tool_calling_iterations=MAX_TURNS,
            use_vllm=args.use_vllm,
            logging_steps=1,
            save_steps=args.save_steps,
            report_to="none",
            model_init_kwargs={"dtype": torch.float16 if fp16 else torch.bfloat16},
            bf16=bf16,
            fp16=fp16,
            use_cpu=not cuda,
        ),
    )
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_state()  # trainer_state.json: the metrics of every step
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
