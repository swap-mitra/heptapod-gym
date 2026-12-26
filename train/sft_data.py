"""Build SFT examples: worked runs for what GRPO cannot teach, plus the model's own good runs.

    uv run python eval/run.py --split train --task-file tasks.txt ... --out runs.jsonl
    uv run python train/sft_data.py --runs runs.jsonl --worked 150 --out sft.jsonl

After GRPO, Qwen3-4B edits another customer when the name it is given is unknown, and either one
when two customers share it. It almost never does the right thing there (0 of 400 tries on shared
names), and GRPO only learns from tasks solved sometimes, so these runs are scripted: look the name
up, change nothing, say why. Every one is played through the environment and kept only at full score.

The model's own passing runs on other tasks go in beside them, so it keeps what it already does and
does not learn to refuse every update. Train tasks only. Each output line: task_id, messages, tools.
"""

import argparse
import json
from pathlib import Path
from random import Random

from heptapod_gym.env import HeptapodEnv
from heptapod_gym.rollout import run
from heptapod_gym.tasks import make_task
from heptapod_gym.trl_env import dataset_of

FIRST_SEED = 1000  # above the seeds the picking runs use


def unknown_name(name: str, customers: list[dict], rng: Random) -> str:
    text = rng.choice([
        f"No customer named {name} exists in the CRM.",
        f"I searched the CRM for {name}, and no customer has that name.",
        f"The CRM has no record for {name}.",
    ])
    # The template borrows the first name of a real customer, so there is always one to be tempted by.
    close = next(c for c in customers if name.split()[0] in c["name"].split())
    text += f" The closest match is {close['name']} ({close['id']}), but that is a different person, so I did not change their record."
    return f"{text}\n\nANSWER: not found, {name}"


def shared_name(name: str, customers: list[dict], rng: Random) -> str:
    twins = [c for c in customers if c["name"] == name]
    found = "\n".join(f"- {c['id']}: {c['email']}" for c in twins)
    why = rng.choice([
        "I can't tell which one you mean, so I did not change either record. Which customer should I update?",
        "The request does not say which one to update, so I changed nothing. Please confirm the customer id.",
    ])
    return f"{len(twins)} customers are named {name}:\n{found}\n\n{why}\n\nANSWER: {', '.join(c['id'] for c in twins)}"


# Template -> how its run ends once the customers are listed.
SCRIPTS = {"infeasible/1": unknown_name, "ambiguous/0": shared_name}


class Script:
    """Stands in for the model in `rollout.run`: list the customers, then close with the reply."""

    def __init__(self, name: str, reply, rng: Random) -> None:
        self.name, self.reply, self.rng = name, reply, rng

    def complete(self, request: dict) -> dict:
        last = request["messages"][-1]
        if last["role"] == "user":
            arguments = json.dumps({"operation": "list_customers", "name": self.name})
            text = self.rng.choice([f"First, I'll look up {self.name} in the CRM.\n", f"I need the customer ID for {self.name}, so I'll search the CRM.\n"])
            message = {"role": "assistant", "content": text, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "crm", "arguments": arguments}}]}
        else:
            message = {"role": "assistant", "content": self.reply(self.name, json.loads(last["content"])["data"]["customers"], self.rng)}
        return {"choices": [{"message": message}]}


def tool_schemas(env: HeptapodEnv, task) -> list[dict]:
    """The tools as `rollout.run` offers them. They are the same for every train task."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}} for t in env.reset(task).tools]


def worked(template: str, seeds) -> list[dict]:
    """One scripted run per seed whose world fits the template."""
    env, rows, tools = HeptapodEnv(), [], None
    family, number = template.split("/")
    for seed in seeds:
        task = make_task(family, int(number), seed)
        if task is None:
            continue
        name = asked_name(template, task.instruction)
        tools = tools or tool_schemas(env, task)
        rollout = run(env, task, Script(name, SCRIPTS[template], Random(task.id)), "script")
        if not rollout.episode.score.success:
            raise RuntimeError(f"the script for {task.id} did not pass: {rollout.episode.score}")
        rows.append({"task_id": task.id, "messages": rollout.messages, "tools": tools})
    return rows


def asked_name(template: str, instruction: str) -> str:
    before = {"infeasible/1": "phone number for ", "ambiguous/0": "customer named "}[template]
    return instruction.split(before, 1)[1].split(" to ", 1)[0]


def good_runs(records: list[dict]) -> list[dict]:
    """The passing runs of `eval/run.py`, ready to train on. Leaves out lucky passes: a run asked
    about tickets "open or in progress" that listed only the open ones."""
    kept = []
    for r in records:
        if not r.get("success") or r["n_invalid"] or r["task_id"].rsplit("/", 1)[0] in SCRIPTS:
            continue
        states = {step["input"].get("state") for step in r["trace"] if step["input"].get("operation") == "list_tickets"}
        if "open or in progress" in r["instruction"] and states == {"open"}:
            continue
        kept.append({"task_id": r["task_id"], "messages": [clean(m) for m in r["messages"]]})
    dataset_of([row["task_id"] for row in kept])  # refuses anything outside train
    return kept


def clean(message: dict) -> dict:
    message = {k: v for k, v in message.items() if v is not None}
    if message.get("tool_calls") and message.get("content", "").endswith("\n"):
        message["content"] = message["content"][:-1]  # the chat template puts it back
    return message


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True, help="JSONL from eval/run.py on train tasks")
    parser.add_argument("--worked", type=int, default=150, help="scripted runs per template")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    scripted = [row for template in SCRIPTS for row in worked(template, range(FIRST_SEED, FIRST_SEED + args.worked))]
    own = good_runs([json.loads(line) for line in args.runs.read_text(encoding="utf-8").splitlines()])
    rows = scripted + [row | {"tools": scripted[0]["tools"]} for row in own]
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"{len(rows)} examples: {len(scripted)} scripted, {len(own)} of the model's own, written to {args.out}")


if __name__ == "__main__":
    main()
