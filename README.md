<div align="center">

# Heptapod Gym

**A multi-turn RL environment for LLM agents that work across REST, SQL, and SOAP systems.**

An agent completes support-desk tasks with real tool calls. A verifier scores the backends' final state<br>
and one answer line, not the transcript, so claiming success without doing the work earns nothing.

[![CI](https://github.com/swap-mitra/heptapod-gym/actions/workflows/ci.yml/badge.svg)](https://github.com/swap-mitra/heptapod-gym/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![OpenEnv 1.0](https://img.shields.io/badge/OpenEnv-1.0-ffb000)](https://huggingface.co/docs/openenv/index)
[![Docker image](https://img.shields.io/badge/image-ghcr.io-2496ED?logo=docker&logoColor=white)](https://github.com/swap-mitra/heptapod-gym/pkgs/container/heptapod-gym)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Website](https://swap-mitra.github.io/heptapod-gym/) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Tasks](#tasks) · [Baselines](#baselines) · [Training results](#training-results) · [Contributing](CONTRIBUTING.md)

<img src="assets/demo.gif" alt="Two rollouts of one stock-transfer task. The first adds two units to one warehouse, never removes them from the other, answers done and gets reward 0. The second makes both changes, gives the same answer and gets reward 1. A GRPO update then trains the policy on the difference." width="720">

</div>

## Contents

- [Why Heptapod Gym](#why-heptapod-gym)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Tasks](#tasks)
- [Baselines](#baselines)
- [Training results](#training-results)
- [Evaluate a model](#evaluate-a-model)
- [Train](#train)
- [Development](#development)
- [Project status](#project-status)
- [Contributing](#contributing)
- [License](#license)

## Why Heptapod Gym

Enterprise work is spread over systems that do not agree with each other: a CRM, a ticket database, a stock service. An agent has to look things up in one, act in another, cope with rate limits, notice when a request cannot be done, and leave everything else alone.

Heptapod Gym turns that work into tasks with a checkable result. Every world is generated from a seed, every score comes from plain Python over the backends' state, and no judge model is involved. The tools come from [Heptapod](https://github.com/swap-mitra/heptapod), one tool interface over REST, SQL, and SOAP.

## How it works

```mermaid
flowchart LR
  Bank["Task bank<br/>seeded worlds"] --> Env["Environment"]
  Policy["Policy<br/>any LLM"] -- "tool calls" --> Env
  Env -- "observations" --> Policy
  Env --> Registry["Heptapod<br/>tool registry"]
  Registry --> B1["CRM<br/>REST + API key"]
  Registry --> B2["Ticketing<br/>SQL + basic auth"]
  Registry --> B3["Inventory<br/>SOAP + OAuth2"]
  B1 & B2 & B3 -- "final state" --> Verifier["Verifier"]
  Policy -- "ANSWER: line" --> Verifier
  Verifier --> Reward["Reward"]
```

- **Actions.** Each step is either a tool call (`crm`, `ticketing` or `inventory`, with the tool's `operation` and arguments) or the final answer.
- **Answer.** The final answer must end with an `ANSWER:` line. Only that line is scored.
- **End.** The final answer, or the 20-call limit, ends the episode.
- **Reward.** 1 if every expected change is in the backends, nothing else changed, and the answer line holds the expected facts. Each invalid call costs 0.01. The last observation carries the reward and the verifier's full breakdown.

| Component         | Location                 | Responsibility                                                                 |
| ----------------- | ------------------------ | ------------------------------------------------------------------------------ |
| World generator   | `world.py`               | Builds the customers, tickets, and parts of one world from a seed.             |
| Task bank         | `tasks.py`               | Turns a world into tasks, each with its expected changes and answer facts.     |
| Environment       | `env.py`                 | Starts fresh mock backends per episode, routes tool calls, and injects faults. |
| Verifier          | `verify.py`              | Compares backend state before and after, and checks the answer line.           |
| Server and client | `server.py`, `client.py` | The OpenEnv interface over HTTP.                                               |
| TRL connection    | `trl_env.py`             | Typed tools, rewards, and datasets for `GRPOTrainer`.                          |

All paths are under `src/heptapod_gym/`.

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs Python 3.12 or newer if you lack it. Docker instead, to run the published image.
- No API key to run the environment. Evaluating a hosted model uses your own OpenRouter or Anthropic key.
- A GPU, for training only.

## Quick start

The environment is an [OpenEnv](https://huggingface.co/docs/openenv/index) environment. Serve it locally:

```bash
git clone https://github.com/swap-mitra/heptapod-gym.git
cd heptapod-gym
uv run server                      # http://localhost:8000
```

Or run the published image:

```bash
docker run -p 8000:8000 ghcr.io/swap-mitra/heptapod-gym
```

Or build it yourself:

```bash
docker build -t heptapod-gym -f server/Dockerfile .
docker run -p 8000:8000 heptapod-gym
```

Drive an episode with the typed client:

```python
from heptapod_gym.client import HeptapodClient
from heptapod_gym.server import HeptapodAction

with HeptapodClient(base_url="http://localhost:8000").sync() as env:
    obs = env.reset(task_id="lookup/0/10000").observation   # or reset(split="train", seed=0)
    print(obs.instruction)
    env.step(HeptapodAction(tool_name="crm", arguments={"operation": "list_customers"}))
    result = env.step(HeptapodAction(answer="...\nANSWER: <the value asked for>"))
    print(result.reward, result.observation.score)
```

## Tasks

Eight families cover the work, each built from several templates:

| Family              | Example instruction                                                                                                                                                              |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lookup`            | What is Lenpel Navi's phone number?                                                                                                                                              |
| `xsys-join`         | Vio Tenbru called about their hydraulic filter cartridge. Is the part on their unresolved ticket (open or in progress) in stock anywhere? Name only the warehouses that have it. |
| `write`             | Update Daver Dalen's email address to daver.76@mail.example.                                                                                                                     |
| `conditional-write` | If the part on ticket T-2438 has fewer than 19 units in RIX-02, move 1 units there from MIR-05. Otherwise change nothing and tell me how many units RIX-02 has.                  |
| `fault-recovery`    | What state is ticket T-3159 in, and who is it assigned to? _(the ticket system rate-limits calls)_                                                                               |
| `infeasible`        | Close the open ticket for customer C-8167. _(there is no such customer)_                                                                                                         |
| `ambiguous`         | Update the email for the customer named Chio Verri to chio.19@mail.example. _(two customers share the name)_                                                                     |
| `long-horizon`      | Audit every unresolved ticket (open or in progress) assigned to r.ito and list the ones whose part is out of stock in every warehouse.                                           |

Tasks come in four splits by world seed:

| Split        | Seeds            | Use                                          |
| ------------ | ---------------- | -------------------------------------------- |
| `train`      | 0 to 9,999       | Training                                     |
| `validation` | 10,000 to 10,499 | Model selection                              |
| `test`       | 20,000 to 20,999 | Final results; adds held-out templates       |
| `ood`        | 30,000 to 30,499 | Transfer to a backend never seen in training |

The `ood` split adds a fourth backend, billing (REST, OAuth2, amounts in cents, caller-supplied idempotency keys), that no other split uses. It includes a fault where a credit note goes through but its reply is lost, so only a retry with the same idempotency key is safe.

## Baselines

Zero-shot. Collateral is the share of episodes that changed something the task did not ask for.

| Model                  | Split      | Tasks | pass@1 [95% CI] | Collateral |
| ---------------------- | ---------- | ----- | --------------- | ---------- |
| Ministral 3B           | test       | 1,000 | 38% [35, 40]    | 8%         |
| Claude Haiku 5.5       | test       | 726   | 98% [98, 99]    | 0%         |
| Claude Sonnet 5.5      | test       | 74    | 100%            | 0%         |
| Ministral 3B           | ood        | 500   | 28% [25, 32]    | 3%         |
| Claude Haiku 5.5       | ood        | 416   | 98% [97, 99]    | 0%         |
| DeepSeek V4 Flash      | ood        | 453   | 97% [96, 98]    | 0%         |
| Qwen3-4B-Instruct-2507 | validation | 200   | 40% [34, 48]    | 5%         |

Qwen ran on vLLM on one free Kaggle T4 (`kaggle/zero_shot_vllm.ipynb`), one sample per task. `validation` has no held-out templates, so do not compare its row with the `test` rows. Every other model ran through OpenRouter. Ministral ran 4 samples per task at temperature 0.7. The Claude and DeepSeek rows are partial runs (the first tasks in split order, 1 to 4 samples each), and Claude models sample at their default temperature.

## Training results

Qwen3-4B-Instruct-2507, trained in this environment on free Kaggle GPUs: 275 steps of GRPO, then supervised fine-tuning (SFT) on runs the verifier scored 1.

| Split           | Tasks | Base pass@1  | Trained pass@1   | Gain [95% CI]        | Collateral, base to trained |
| --------------- | ----- | ------------ | ---------------- | -------------------- | --------------------------- |
| `test`          | 1,000 | 46% [42, 49] | **80%** [77, 82] | +33.9 [+31.0, +36.9] | 4% to 8%                    |
| `ood` (billing) | 500   | 53% [49, 58] | **73%** [69, 77] | +19.2 [+14.8, +23.8] | 0% to 9%                    |

- **It carries over to a new system.** Billing was never used in training, and the model still gained 19 points there.
- **It carries over to new requests.** On `test`, held-out templates went from 53% to 72%, and templates that were in training from 39% to 86%.
- **Everyday work is solid.** `lookup` and `write` reached 100% on `test`, from 62% and 50%, and `fault-recovery` 98%.
- **Both stages helped.** On the 200 `validation` tasks, GRPO took the model from 40% to 72%, and SFT to 86%. GRPO alone was not run on `test` or `ood`.

Both models ran once per task at temperature 0.7 with replies capped at 4,096 tokens, so there is no pass^k. `test` and `ood` were scored once, after every training choice was fixed. Collateral rose on both splits; see [Known limits](#known-limits).

## Evaluate a model

Run a model over a split (OpenRouter, Anthropic or a local Ollama server):

```bash
OPENROUTER_API_KEY=... uv run python eval/run.py --model <model id> --split test --n 1000 --samples 4 --temperature 0.7
```

Build the results table from saved runs:

```bash
uv run python eval/report.py results/*.jsonl
uv run python eval/report.py --compare results/a.jsonl results/b.jsonl   # paired bootstrap
```

The report gives pass@1, pass^2 and pass^4, collateral and churn rates, each with a 95% bootstrap interval over tasks, plus per-family success.

`.github/workflows/baselines.yml` runs the API baselines on GitHub Actions on demand.

## Train

### Algorithm

`train/grpo.py` uses **GRPO** (Group Relative Policy Optimization, from the [DeepSeekMath paper](https://arxiv.org/abs/2402.03300)) through TRL. The model tries each task several times, and each try is scored against the average of its group, so there is no value network to train. Tries that beat their group become more likely. A group where every try scores the same teaches nothing, so the best training tasks are the ones the model solves only sometimes.

| Part            | Setting                                                                                        |
| --------------- | ---------------------------------------------------------------------------------------------- |
| Advantage       | Reward minus the group mean, divided by the group's standard deviation                         |
| Loss            | TRL's default, the [DAPO](https://arxiv.org/abs/2503.14476) variant of the GRPO loss           |
| Group size      | 8 rollouts per task by default (`--num-generations`)                                           |
| Reward          | The verifier's 0 or 1, minus 0.01 per invalid call; a shaped reward is available for ablations |
| Weights trained | LoRA adapters (rank 16) on all linear layers                                                   |

The environment itself is not tied to an algorithm: any trainer that can call the server can use it. `train/sft.py` adds supervised fine-tuning on verified solutions, for tasks the model never gets right by itself (see [Integrations](#integrations)).

### Integrations

- **TRL.** `train/grpo.py` trains a policy with `GRPOTrainer`'s `environment_factory` (`heptapod_gym.trl_env`). Install the extra dependencies with `uv sync --group train`.
- **verifiers** (Prime Intellect's Environments Hub). `hub/` packages the environment as a verifiers taskset over a running server, with the same tasks in the same order as `eval/run.py`. It is its own uv project, because verifiers runs on Linux only.
- **Picking tasks.** `train/pick_tasks.py` keeps the train tasks a model solves only sometimes, from an `eval/run.py --split train --samples 4` run; `kaggle/pick_tasks.ipynb` does both on a free T4, with the newest checkpoint of the last training run. To try chosen tasks instead of the first ones, give `eval/run.py` a `--task-file`. Train on the list with `train/grpo.py --task-file`.
- **Long runs.** `train/grpo.py` saves a checkpoint every 25 steps, and `--resume <checkpoint folder>` continues a run that was cut off. `kaggle/grpo_train.ipynb` runs 500 steps on a free T4, on the 106 tasks picked for Qwen3-4B, and continues across sessions.
- **Teaching what GRPO cannot.** GRPO needs a task to go right sometimes. For the ones that never do, `train/sft_data.py` builds examples (scripted runs that the verifier scores 1, plus the model's own passing runs) and `train/sft.py` trains on them, continuing a checkpoint. `kaggle/sft_train.ipynb` does both on a free T4.
- **Final scores.** `kaggle/final_scores.ipynb` runs the base model and the chosen checkpoint once on 1,000 `test` and 500 `ood` tasks, one free T4 each.
- **Free GPUs.** `kaggle/grpo_smoke.ipynb` runs 10 GRPO steps with Qwen3-4B on one free Kaggle T4, in about 8 minutes. It checks that training runs; it is too short to improve the model.

### Ablation switches

- **Faults.** `--faults off|default|up` on `eval/run.py`, the `faults` option of the server's `reset`, and `trl_env.dataset(..., faults=)`. `off` removes every injected fault; `up` adds ticketing rate limits to every task.
- **Shaped reward.** `trl_env.heptapod_shaped_reward` replaces `heptapod_reward` with partial credit for the share of expected changes and answer facts present. Collateral, forbidden values and the other guards still score 0.

## Development

```bash
uv run --locked pytest      # the test suite; starts the mock backends in-process
openenv validate .          # Linux only: builds the image and replays validation/runtime.json
```

### Repository layout

```
src/heptapod_gym/  environment, task bank, verifier, server, client, TRL connection
eval/              run a model over a split, build the results table
train/             GRPO and SFT training, task picking
kaggle/            notebooks for free Kaggle GPUs
hub/               the environment as a verifiers taskset
server/            Dockerfile and OpenEnv app entry point
spike/             comparison of two ways to expose Heptapod's tools through OpenEnv
tests/             the test suite, including red-team cases for the verifier
```

## Project status

The environment, the verifier, the API baselines, and a first [trained model](#training-results) are done. Next is teaching the model to stop when a request cannot be done as asked.

### Known limits

- The trained model does not always stop when it should. SFT fixed the two cases it was trained on (0 wrong edits in 56 `test` tasks), but on held-out templates wrong edits rose from 13 to 73 of 446 tasks. For example, it stops when asked to change the email of a name two customers share, yet changes both when asked for the phone number. On billing, when a credit is more than the balance, it issues a smaller one.
- Long tasks stay hard for the trained model: `long-horizon` went from 3% to 36%, and one of its held-out templates was never solved.
- One `long-horizon` template, "assign every open ticket", can ask for more writes than the 20-call limit allows. In the `test` split that is 46 of its 1,000 tasks, none of them among the first 1,000 test tasks used for the baselines.
- An `infeasible` task about an unknown customer name can be passed by guessing a wrong customer id and answering "not found", without searching for the name.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and conventions, and [SECURITY.md](SECURITY.md) to report a vulnerability privately. Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

Released under the [MIT License](LICENSE).
