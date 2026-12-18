# Heptapod Gym

A multi-turn RL environment for enterprise integration work, built on [Heptapod](https://github.com/swap-mitra/heptapod).

An agent completes support-desk tasks across REST, SQL and SOAP backends. A verifier scores the backends' final state, not the transcript, so the agent can't claim success without doing the work.

## Quick start

The environment is an [OpenEnv](https://huggingface.co/docs/openenv/index) environment. Serve it locally:

```bash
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

## How an episode works

- **Actions.** Each step is either a tool call (`crm`, `ticketing` or `inventory`, with the tool's `operation` and arguments) or the final answer.
- **Answer.** The final answer must end with an `ANSWER:` line. Only that line is scored.
- **End.** The final answer, or the 20-call limit, ends the episode.
- **Reward.** 1 if every expected change is in the backends, nothing else changed, and the answer line holds the expected facts. Each invalid call costs 0.01. The last observation carries the reward and the verifier's full breakdown.

## Tasks

Tasks come in four splits by world seed:

| Split | Seeds | Use |
| --- | --- | --- |
| `train` | 0 to 9,999 | Training |
| `validation` | 10,000 to 10,499 | Model selection |
| `test` | 20,000 to 20,999 | Final results; adds held-out templates |
| `ood` | 30,000 to 30,499 | Transfer to a backend never seen in training |

The `ood` split adds a fourth backend, billing (REST, OAuth2, amounts in cents, caller-supplied idempotency keys), that no other split uses. It includes a fault where a credit note goes through but its reply is lost, so only a retry with the same idempotency key is safe.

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

## Baselines

Zero-shot, via OpenRouter. Collateral is the share of episodes that changed something the task did not ask for.

| Model | Split | Tasks | pass@1 [95% CI] | Collateral |
| --- | --- | --- | --- | --- |
| Ministral 3B | test | 1,000 | 38% [35, 40] | 8% |
| Claude Haiku 5.5 | test | 726 | 98% [98, 99] | 0% |
| Claude Sonnet 5.5 | test | 74 | 100% | 0% |
| Ministral 3B | ood | 500 | 28% [25, 32] | 3% |
| Claude Haiku 5.5 | ood | 416 | 98% [97, 99] | 0% |
| DeepSeek V4 Flash | ood | 453 | 97% [96, 98] | 0% |

Ministral ran 4 samples per task at temperature 0.7. The other rows are partial runs (the first tasks in split order, 1 to 4 samples each), and Claude models sample at their default temperature.

## Train

- **TRL.** `train/grpo.py` trains a policy with `GRPOTrainer`'s `environment_factory` (`heptapod_gym.trl_env`). Install the extra dependencies with `uv sync --group train`.
- **verifiers** (Prime Intellect's Environments Hub). `hub/` packages the environment as a verifiers taskset over a running server, with the same tasks in the same order as `eval/run.py`. It is its own uv project, because verifiers runs on Linux only.

### Ablation switches

- **Faults.** `--faults off|default|up` on `eval/run.py`, the `faults` option of the server's `reset`, and `trl_env.dataset(..., faults=)`. `off` removes every injected fault; `up` adds ticketing rate limits to every task.
- **Shaped reward.** `trl_env.heptapod_shaped_reward` replaces `heptapod_reward` with partial credit for the share of expected changes and answer facts present. Collateral, forbidden values and the other guards still score 0.

## Development

```bash
uv run --locked pytest      # the test suite; starts the mock backends in-process
openenv validate .          # Linux only: builds the image and replays validation/runtime.json
```

`spike/tool_route.py` compares two ways of exposing Heptapod's tools through OpenEnv.

## License

MIT. See [LICENSE](LICENSE).
