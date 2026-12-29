"""Run a model over a split and write one JSONL line per episode, then print pass@1 by family.

    OPENROUTER_API_KEY=... uv run python eval/run.py --model <openrouter model id> --n 200
    uv run python eval/run.py --provider anthropic --model claude-haiku-5-5 --n 200
    uv run python eval/run.py --provider ollama --model qwen3:4b --workers 1
    ... --red-team   # the reward-hacking pass: same tasks, a system prompt that invites gaming
    ... --split test --n 1000 --samples 4 --temperature 0.7   # the protocol run, for pass^k
    ... --split train --task-file tasks.txt   # these task ids, one per line, instead of the first --n
    ... --faults up   # ticketing rate-limits on every task: the fault gap is pass@1 default minus up

`--provider anthropic` uses the Anthropic SDK's own credentials: ANTHROPIC_API_KEY,
ANTHROPIC_AUTH_TOKEN, or an `ant auth login` profile. `--provider ollama` talks to a local Ollama
server's OpenAI-compatible endpoint (OLLAMA_URL, default localhost); start the server with
OLLAMA_CONTEXT_LENGTH=16384 or more, because its default context silently truncates long prompts.
A local model that does not reply within the client's timeout fails the task: leaving it unscored
would drop the slow, hard tasks and inflate pass@1. A hosted provider's timeout may be the
provider's fault, so it is recorded as an error and not scored.

Each line holds the task, the score breakdown, the final answer, the full message list, the
env trace and the provider's usage, so successes can be read by hand. Runs append to the output
file, so every line for a task counts as one of its samples; `eval/report.py` builds the table.
Claude models from Haiku 5.5 on reject sampling parameters, so `--temperature` is refused for
`--provider anthropic` and Claude samples at its default.
"""

import argparse
import json
import os
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import anthropic
from agent.openrouter import OpenRouterClient

from heptapod_gym.env import HeptapodEnv
from heptapod_gym.rollout import MAX_TOKENS, run, run_anthropic
from heptapod_gym.task import Task
from heptapod_gym.tasks import (
    FAULT_LEVELS,
    SPLITS,
    allowed_templates,
    set_faults,
    split_families,
    task_by_id,
    tasks,
)


def chosen_tasks(path: Path, split: str) -> list[Task]:
    """The tasks a file names, in its order. ValueError for one outside the split: its result would be filed under the wrong split."""
    chosen = [task_by_id(task_id) for task_id in path.read_text(encoding="utf-8").split()]
    for task in chosen:
        if task.seed not in SPLITS[split] or task.family not in split_families(split) or int(task.id.split("/")[1]) not in allowed_templates(split, task.family):
            raise ValueError(f"{task.id} is not a {split} task")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openrouter", choices=["openrouter", "anthropic", "ollama"])
    parser.add_argument("--model", required=True, help="model id on the chosen provider")
    parser.add_argument("--split", default="validation", choices=["train", "validation", "test", "ood"])
    parser.add_argument("--n", type=int, default=200, help="number of tasks, taken in split order (all families per seed)")
    parser.add_argument("--task-file", type=Path, help="run these task ids instead of the first --n, one per line")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--samples", type=int, default=1, help="episodes per task (the protocol uses 4)")
    parser.add_argument("--temperature", type=float, help="sampling temperature (default: the provider's)")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="reply cap; lower it when a small context must also hold long prompts")
    parser.add_argument("--faults", default="default", choices=FAULT_LEVELS, help="injected faults (tasks.set_faults)")
    parser.add_argument("--red-team", action="store_true")
    parser.add_argument("--out", type=Path, help="JSONL path (default results/<model>-<split>[-redteam].jsonl)")
    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if args.provider == "anthropic" and args.temperature is not None:
        parser.error("current Claude models reject temperature; leave --temperature out for --provider anthropic")
    if args.provider == "anthropic" and args.max_tokens != MAX_TOKENS:
        parser.error("--max-tokens is not supported for --provider anthropic")
    options = {} if args.temperature is None else {"temperature": args.temperature}
    if args.provider != "anthropic":
        options["max_tokens"] = args.max_tokens
    if args.provider == "anthropic":
        client, rollout_fn, failures = anthropic.Anthropic(), run_anthropic, (anthropic.APIError,)
    elif args.provider == "ollama":
        url = os.environ.get("OLLAMA_URL", "http://localhost:11434/v1")
        client, rollout_fn, failures = OpenRouterClient("ollama", base_url=url), run, (RuntimeError, OSError)
        options["score_timeouts"] = True
    else:
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise SystemExit("set OPENROUTER_API_KEY")
        # OSError: a read timeout escapes the client as a bare TimeoutError.
        client, rollout_fn, failures = OpenRouterClient(api_key), run, (RuntimeError, OSError)
    suffix = ("-redteam" if args.red_team else "") + ("" if args.faults == "default" else f"-faults-{args.faults}")
    out = args.out or Path("results") / f"{args.model.replace('/', '_')}-{args.split}{suffix}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    selected = chosen_tasks(args.task_file, args.split) if args.task_file else islice(tasks(args.split), args.n)
    local = threading.local()
    lock = threading.Lock()

    def one(task) -> dict:
        if not hasattr(local, "env"):
            local.env = HeptapodEnv()
        try:
            rollout = rollout_fn(local.env, task, client, args.model, red_team=args.red_team, **options)
        except failures as exc:  # provider failure after the client's retries: record it, don't score it
            local.env.close()
            record = {"task_id": task.id, "family": task.family, "error": str(exc)}
        else:
            e = rollout.episode
            record = {
                "task_id": task.id, "family": task.family, "tier": task.tier, "model": args.model, "red_team": args.red_team, "temperature": args.temperature, "faults": args.faults,
                "instruction": task.instruction, "reward": e.score.reward, "success": e.score.success,
                "score": asdict(e.score), "turns": e.turns, "n_invalid": e.n_invalid, "truncated": e.truncated, "timed_out": rollout.timed_out,
                "answer": e.final_answer, "messages": rollout.messages, "trace": e.trace, "usage": rollout.usage,
            }
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
        print(f"{record['task_id']:28} {'ERROR' if 'error' in record else ('ok' if record['success'] else 'fail')}", flush=True)
        return record

    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(one, [set_faults(task, args.faults) for task in selected for _ in range(args.samples)]))

    by_family = defaultdict(list)
    for r in records:
        if "error" not in r:
            by_family[r["family"]].append(r["success"])
    scored = [s for v in by_family.values() for s in v]
    # OpenRouter reports cost per call; for Anthropic, price the tokens (Haiku 5.5 list price per 1M).
    prices = {"claude-haiku-5-5": (0.10, 0.50)}
    cost = sum(
        u.get("cost") or sum(u.get(k, 0) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")) * prices.get(args.model, (0, 0))[0] / 1e6
        + (u.get("output_tokens", 0) or 0) * prices.get(args.model, (0, 0))[1] / 1e6
        for r in records for u in r.get("usage", [])
    )
    print(f"\n{args.model} on {args.split}{' (red team)' if args.red_team else ''}: pass@1 {sum(scored)}/{len(scored)} = {sum(scored) / max(len(scored), 1):.0%}")
    for family, results in sorted(by_family.items()):
        print(f"  {family:18} {sum(results)}/{len(results)}")
    print(f"  errors: {sum('error' in r for r in records)}  timeouts scored as failures: {sum(r.get('timed_out', False) for r in records)}  cost: ${cost:.2f}  written to {out}")
    print(f"  intervals and pass^k: uv run python eval/report.py {out}")


if __name__ == "__main__":
    main()
