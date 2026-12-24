"""Pick the train tasks a model solves sometimes, for `train/grpo.py --task-file`.

    uv run python eval/run.py --split train --samples 4 --temperature 1 ... --out picks.jsonl
    uv run python train/pick_tasks.py picks.jsonl --samples 4 --out train-tasks.txt

GRPO scores each rollout against its group, so a task the model always or never solves teaches it
nothing (the training plan's curriculum). A task counts only with all its samples scored: a run cut
off by a time limit, or a provider error, says too little about it.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, help="JSONL from eval/run.py")
    parser.add_argument("--samples", type=int, required=True, help="the --samples of that run")
    parser.add_argument("--out", type=Path, required=True, help="the kept task ids, one per line")
    args = parser.parse_args()

    outcomes = defaultdict(list)
    with args.results.open(encoding="utf-8") as lines:
        for record in map(json.loads, lines):
            if "error" not in record:
                outcomes[record["task_id"]].append(record["success"])
    passes = {task: sum(results) for task, results in outcomes.items() if len(results) == args.samples}
    kept = [task for task, n in passes.items() if 0 < n < args.samples]

    # Per template, not only per family: a family can be mixed because one template is easy and another impossible.
    table = defaultdict(Counter)
    for task, n in passes.items():
        table[task.rsplit("/", 1)[0]]["never" if n == 0 else "always" if n == args.samples else "sometimes"] += 1
    print(f"{'template':22}{'never':>7}{'sometimes':>11}{'always':>8}")
    for template, counts in sorted(table.items()):
        print(f"{template:22}{counts['never']:>7}{counts['sometimes']:>11}{counts['always']:>8}")
    if not kept:
        raise SystemExit("no task was solved sometimes, so there is nothing to train on")
    args.out.write_text("".join(f"{task}\n" for task in kept), encoding="utf-8")
    print(f"pass@1 {sum(passes.values()) / (len(passes) * args.samples):.0%}; kept {len(kept)} of {len(passes)} tasks ({len(kept) / len(passes):.0%}), written to {args.out}")


if __name__ == "__main__":
    main()
