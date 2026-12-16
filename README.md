# Heptapod Gym

A multi-turn RL environment for enterprise integration work, built on [Heptapod](https://github.com/swap-mitra/heptapod). An agent completes support-desk tasks across REST, SQL and SOAP backends, and a verifier scores the backends' final state, not the transcript.

## Run it

The environment is an [OpenEnv](https://huggingface.co/docs/openenv/index) environment. Serve it locally:

```bash
uv run server                      # http://localhost:8000
# or in Docker
docker build -t heptapod-gym -f server/Dockerfile .
docker run -p 8000:8000 heptapod-gym
```

Then drive an episode with the typed client:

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

Each step is a tool call (`crm`, `ticketing` or `inventory`, with the tool's `operation` and arguments) or the final answer, which must end with an `ANSWER:` line. The final answer, or the 20-call limit, ends the episode, and the observation carries the reward and the verifier's breakdown.

`openenv validate .` checks the package on Linux: it builds the image and replays `validation/runtime.json`, an oracle episode.

Tasks come in four splits by world seed: `train`, `validation`, `test` (which adds held-out templates), and `ood`. The `ood` split adds a fourth backend, billing (REST, OAuth2, amounts in cents, caller-supplied idempotency keys), that no other split ever uses, to test transfer to a system the policy never trained on. It includes a fault where a credit note goes through but its reply is lost, so only a retry with the same idempotency key is safe. `uv run python eval/run.py --split ood ...` scores a model on it.

`eval/run.py --samples 4 --temperature 0.7` plays each task four times, as the evaluation protocol asks, and `uv run python eval/report.py results/*.jsonl` rebuilds the results table from the saved runs: pass@1, pass^2 and pass^4, collateral and churn rates with 95% bootstrap intervals over tasks, plus per-family success. `--compare A B` runs a paired bootstrap on the tasks both runs share.

For the ablations, `--faults off|default|up` (also a `reset` option on the server, and `trl_env.dataset(..., faults=)`) removes every injected fault or adds ticketing rate limits to every task, and `trl_env.heptapod_shaped_reward` replaces `heptapod_reward` with partial credit for the share of expected changes and answer facts present. Collateral, forbidden values and the other guards still score 0 under shaping.

To train or evaluate with it:

- **TRL**: `train/grpo.py` trains a policy with `GRPOTrainer`'s `environment_factory` (`heptapod_gym.trl_env`). Install the extra dependencies with `uv sync --group train`.
- **verifiers** (Prime Intellect's Environments Hub): `hub/` packages the environment as a verifiers taskset over a running server, with the same tasks in the same order as `eval/run.py`. It is its own uv project, because verifiers runs on Linux only.

Early development. `spike/tool_route.py` compares two ways of exposing Heptapod's tools through OpenEnv; run it with `uv run python spike/tool_route.py`.
