# AGENTS.md

Workflow, conventions and current status for agents working here. Not a source of truth for what to build.

## Project

Heptapod Gym: a multi-turn RL environment for enterprise integration work, built on Heptapod (`../adapter-kit`, github.com/swap-mitra/heptapod). An agent completes support-desk tasks across REST, SQL and SOAP backends with different auth and faults; the verifier scores the backends' final state and the final `ANSWER:` line, not the transcript. Repo: github.com/swap-mitra/heptapod-gym. The environment, its verifiers and honest eval numbers are the deliverable.

**Source of truth:** `../adapter-kit/Heptapod Gym RL Environment Spec.md` (local only, never committed). Read it before changing scope; update it in the same change when code and spec drift. Heptapod changes go through Heptapod's own specs (`../adapter-kit/specs/`, FR9 for gym hooks), never patched from here.

**Done means** (spec): pip-installable env published as an OpenEnv Hugging Face Space, one command reproduces the results table, trained LoRA weights on Hugging Face.

## Layout

```
src/heptapod_gym/
  world.py      # procedural world per seed, mocks started in-process via Heptapod's create_app
  env.py        # HeptapodEnv core (framework-free), MAX_TURNS = 20
  task.py, tasks.py   # task bank: 8 families x 4-5 templates; splits train/validation/test by seed; templates 2-3 held out to test; OOD_FAMILIES (billing) only in split `ood`
  verify.py     # reward = success - 0.01 * n_invalid; strict about entities nobody asked for
  rollout.py    # model loops (OpenRouter-compatible, Anthropic)
  server.py, client.py   # OpenEnv server (HeptapodEnvironment) and typed client
  trl_env.py    # TRL GRPOTrainer environment_factory: HeptapodToolEnv, heptapod_reward, dataset
server/         # OpenEnv app.py + Dockerfile (root openenv.yaml)
validation/runtime.json   # `openenv validate` probe, an oracle episode (test keeps it at 1.0)
eval/run.py     # pass@1 by family over a split; JSONL to results/ (gitignored)
train/grpo.py   # LoRA GRPO with TRL (uv group `train`)
hub/            # own uv project: verifiers taskset for Prime Intellect's Environments Hub (Linux only)
spike/          # week-0 tool-route spike
site/           # landing page (GitHub Pages, https://swap-mitra.github.io/heptapod-gym/); its facts must match the README (tests/test_site.py)
```

## Commands

```bash
uv run --locked pytest                 # 430 tests; starts mocks in-process, no docker compose
uv run server --port 8000              # OpenEnv server
uv run python eval/run.py --model <openrouter id> --n 200      # needs OPENROUTER_API_KEY
uv run python eval/run.py --provider anthropic --model claude-haiku-5-5 --n 200
uv sync --group train && uv run python train/grpo.py --model <hf id> --server http://localhost:8000
openenv validate .                     # package mode, Linux only (see Gotchas)
cd hub && uv run --locked pytest       # Linux only
```

CI (`.github/workflows/ci.yml`): `test`, `hub`, and `container` (package-mode `openenv validate .`, build and run the image, `openenv validate --url`, one scored episode through the client).

## Conventions

- uv project, Python 3.12, `uv run --locked`. Pins: `openenv==1.0.0`, `trl==1.20.0` (environment_factory is experimental), `verifiers[openenv]==0.5.1` in `hub/`. Heptapod is a git dependency at `721dbdf` until Heptapod 0.2.0 is on PyPI.
- TRL turns every public method of the env class except `reset` into a tool: keep `HeptapodToolEnv`'s public surface to `reset` and the three tools (a test enforces it).
- Tool schemas for TRL are generated from Heptapod's `input_schema`; a test checks they match.
- Tests: no real LLM calls; scripted clients. A bug fix starts with a failing test.
- Commits: imperative subject, body says why, no Co-Authored-By trailer, no tool footers. Commit or push only when asked. Push with `GH_TOKEN=$(gh auth token -u swap-mitra)` (the active gh account is a work account). Filter CI runs by workflow and commit sha before reporting.
- Never commit: the gym spec, `.env`, `results/`. The OpenRouter key lives in `../adapter-kit/.env`; load it per command, never print it.

## Gotchas (Windows dev machine)

- verifiers imports `fcntl`, and OpenEnv 1.0's package-mode validate uses `os.O_DIRECTORY`: both Linux only. Run `hub/` tests in WSL Ubuntu with a separate venv (`UV_PROJECT_ENVIRONMENT=$HOME/.venvs/gym-hub`). For `openenv validate .` locally, a `docker:dind` container works (Ubuntu WSL has no Docker Desktop integration). CI covers both.
- Docker Desktop needs the WslService running; laptop RAM is tight (~3.5 GB free), so local model runs get killed. Training belongs on a rented GPU.
- `uv run server` honours `--host/--port` since `b523a8a`.
- Ports get reused across episodes (Linux reused 348 of 3,000 binds), and Heptapod's auth layer caches OAuth2 tokens by token URL, so a new mock could receive a dead server's token (401 every call). `env.forget_tokens` drops them at each reset; it reads Heptapod's private `core.auth._tokens`. Found as a CI flake on 2026-12-16 (billing tokens live 300 s).

## Status (as of 2026-12-18)

Stage: spec weeks 5 to 6 (packaging, baselines). Environment, verifiers, OpenEnv packaging, TRL connection and Hub wrapper are built and in CI. Nothing is published yet. GPU work is parked (2026-12-16) until the user picks a provider; work continues on everything that runs without one.

Done:
- Weeks 0 to 2: tool-route spike (plain tool-call actions), world generator, `HeptapodEnv`; 1,000 random episodes clean.
- Weeks 3 to 4: task bank (8 families x 4 templates), verifier with answer-line scoring, oracle scores 1.0, red-team pass.
- Difficulty check moved to the policy (Dec 8): Claude Haiku 5.5 solves 200/200 on validation (ceiling row). Policy candidates zero-shot pass@1 on validation: Qwen3-4B-Instruct 23/61 = 38% (partial, local run stopped for memory), Ministral 3B 57/195 = 29%. LFM 3 1.7B unmeasured (OpenRouter provider rate-limits every request). Exit check (5 to 70%) met. Raw JSONL in `results/`.
- OpenEnv packaging (Dec 11): server, client, Dockerfile, `openenv.yaml` with a validation block; on `openenv==1.0.0` (the renamed `openenv-core`). Package validation: manifest and 10 runtime checks pass, verdict WARN (disk limit not provable), exit 0.
- TRL connection (Dec 11, `feaca94`): one-step CPU GRPO smoke with Qwen3-0.6B completed and saved an adapter, but reward 0 and no tool calls, so it proves plumbing only.
- Hub wrapper (Dec 11, `92319f9`): verifiers' built-in OpenEnv taskset plus our task list; tests pass on Linux. Not run end to end with a model (verifiers' default runtime is a Prime sandbox). Not published.

Left, in spec order:
1. GPU: free GPUs only: Kaggle notebooks (~30 GPU h/week, T4 x2 or P100) with a small model. Never start paid GPU or API spend without explicit approval from the user.

   **Policy model: Qwen3-4B-Instruct-2507, trainable (Dec 23): 81/200 = 40% [34, 48] on validation**, vLLM 0.32.0 on one Kaggle T4 (`kaggle/zero_shot_vllm.ipynb`), 0 errors, 0 timeouts, collateral 5% [2, 8], 2.71 turns. By family: infeasible 100%, fault-recovery 90%, xsys-join 63%, conditional-write 27%, long-horizon 10%, lookup 10%, ambiguous 5%, write 0%. Main failure, read by hand in the earlier partial run: given only a name, it invents an id such as C-1001 (the schema's example), gets a 404 and answers "not found" without calling `list_customers` (14 of 20 lookup, write and ambiguous tasks). The same shortcut passes `infeasible/1`, so part of the infeasible 100% is luck.

   **GRPO smoke run passed (Dec 23): 10 of 10 steps on one Kaggle T4**, `kaggle/grpo_smoke.ipynb` (clones `main`, so push `train/grpo.py` changes first): fp16, group 4, one rollout per backward pass (`--batch-size 1 --grad-accum 4`), 4,096 tokens per rollout. Peak 12,425 MiB, 39 s per step (19 to 80), 8 min in all, adapter saved. Mean reward 0.475, but only 2 of 10 groups mixed passes and failures (steps 4 and 6), and only those carry gradient. It shows the loop trains, not that the model improves. An earlier run died in step 4 (peak 14,299 MiB) when attention fell back to PyTorch's math kernel; `779c190` avoids that on fp16 GPUs.

   **Task picking done (Dec 24).** 733 train tasks, 4 tries each: pass@1 40%, 106 kept (`train/qwen3-4b-instruct-tasks.txt`). `write` passed 1 of 296: the model calls a made-up customer id (mostly `C-1001`, the example in Heptapod's tool description) instead of looking the name up, then answers "not found". The same habit fails most `lookup` tasks and passes every unknown-customer `infeasible` task, so compare results per family. About 23 kept tasks reward looking the name up; no SFT before GRPO.
   **GRPO round 1 done (Dec 26): 40% to 72% on validation**, +33.0 [+24.5, +41.0] on the same 200 tasks (`kaggle/score_adapter.ipynb`). `kaggle/grpo_train.ipynb` stopped at step 275 of 500 after 523 min (about 114 s per step, learning rate 5e-5); reward levelled off from about step 75. By family, base to trained: write 0 to 95%, lookup 10 to 100%, conditional-write 20 to 87%, long-horizon 10 to 38%, ambiguous 5 to 35%, xsys-join 63 to 80%, fault-recovery 90 to 90%, infeasible 100 to 63%. It no longer invents `C-1001`. No sign of reward hacking in the 79 new passes, but 7 are lucky (they skipped in-progress tickets).
   **Its flaw: it edits the wrong customer.** Collateral rose from 4% to 10%. For an unknown name (`infeasible/1`) it updates a similar one, 10 of 10; for a shared name (`ambiguous/0`) it updates one or both, 10 of 10 (base 8 of 10). Likely cause: picking kept only tasks the base solved sometimes, so neither template was in training.
   **Round 2 picking (Dec 26): GRPO has almost no signal on the flaw.** 935 of 2,956 episodes in 180 min with checkpoint 275 (three times slower than the Dec 24 run, cause not known), 789 with collateral. `infeasible/1`: 92 of 100 tasks never solved, 8 sometimes. `ambiguous/0`: 0 of 100, in 400 tries. The other templates got 1 or 2 tasks each, too few to read.
   **SFT from checkpoint 275 done (Dec 28): 72% to 86% on validation**, +14.0 [+8.5, +19.5] on the same 200 tasks, collateral 10% to 0%; against base, 40% to 86%, +46.0 [+39.0, +53.0]. `kaggle/sft_train.ipynb` trained on 867 examples (300 scripted for `infeasible/1` and `ambiguous/0`, 567 of the checkpoint's own passing runs), 434 steps in 171 min; `checkpoint-434` is the result. Both templates went from 0 to 10 of 10 with no write calls. `ambiguous` 35 to 95%, `infeasible` 63 to 100%, `long-horizon` 38 to 48%, no family lower. 31 tasks gained, 3 lost; no lucky pass or reward hacking among the 31. Report this as SFT, apart from the GRPO result.
   **Still failing:** `long-horizon/1` 1 of 9 and `xsys-join/4` 5 of 10; the failures read include giving up on a lower-case part number (`mo-875`) after one "does not exist" and believing nobody has tickets when the list comes back unfiltered.
   **Final scores done (Dec 29), base to `checkpoint-434`, one sample per task:** test (1,000 tasks) 46% [42, 49] to 80% [77, 82], +33.9 [+31.0, +36.9]; ood billing (500) 53% [49, 58] to 73% [69, 77], +19.2 [+14.8, +23.8]. 0 errors, no context overflow, 5 and 1 timeouts. `kaggle/final_scores.ipynb`; files in local `results/`. These splits are now used: do not tune on them and score again.
   **Held-out templates gain less:** train templates (0, 1, 4) 39.4 to 85.6%, held-out ones (2, 3) 53.4 to 72.0%, +18.6 [+15.0, +22.4].
   **The wrong-edit fix did not generalise.** Collateral rose from 4 to 8% on test and 0 to 9% on billing. On `ambiguous/0` and `infeasible/1` it is 0 of 56, but on held-out templates it is 73 of 446 (base 13): `ambiguous/2` 23 of 28 (changes both customers who share the name), `ambiguous/3` 28 of 28 (closes one of several tickets), `infeasible/2` 22 of 28 (ships what is left when stock is short). On billing, `billing-infeasible/0` is 41 of 42 (issues a smaller credit note when the amount is over the balance; base 1). It learned the two trained cases, not "stop when the request cannot be done as asked".
   **Other weak spots:** `long-horizon/3` 0 of 27 (24 ran out of the 20 turns), `billing-join/1` 35 to 23 of 42 (18 gave up without a valid call). Some billing failures are only the answer line: `billing-infeasible/1` says "paid" in the text but not in `ANSWER`, and 17 of `billing-fault/1` add the invoice id.

   **Qwen3-1.7B is out (Dec 23): 8/200 = 4% [2, 7] on vLLM**, 22 timeouts, collateral 2%, thinking on. 6 of the 8 passes are `infeasible` tasks; the other families total 2/170. The earlier Ollama run gave 4% [1, 6] but was flawed: Ollama silently drops calls to tools that do not exist, so the reply arrives empty and the episode ends. Use vLLM, not Ollama, for tool-calling evals. 72 of 366 vLLM replies were also empty; vLLM's parser keeps unknown calls, so the cause there is not known (likely thinking that never closes).

   **When the user pastes the table, decide by pass@1** (the spec's rule: under ~5%, GRPO groups rarely contain a success):
   - under 5%: not trainable as is. Next: SFT first on verified trajectories, or one size up.
   - 5% to 60%: trainable. Next: a 10-step GRPO smoke run on Kaggle (LoRA, small group and batch, e.g. group 4, batch 4 to 8 tasks; T4 has no bf16, use fp16; the gym server runs in the same VM, keep sessions few, memory is tight). Plan it with the user before writing it.
   - over 80%: too easy for this model; little headroom, consider harder tiers or `--faults up`.
   Read the report's `timeouts` column first: a reply slower than the client's 120 s fails the task (local models only, 2026-12-23), so pass@1 is a lower bound when timeouts are many.
   Also read collateral and per-family rows, and compare with Ministral 3B (29% on validation, 38% on test). Record the result in this Status section, the gym spec (Evaluation protocol, Baselines) and SHARED-CONTEXT, and add the row to the README baseline table if it is a full 200-task run. Qwen3-1.7B is a hybrid thinking model (no 2507 instruct at this size); Ollama runs it with thinking on, which costs tokens; note this when reading the result.

   Later, if trainable: SFT data from a cheap open model via API needs the user's approval; otherwise GRPO directly from the base model. A trained-model result unblocks publishing (PyPI and Environments Hub are on hold until training is done, user 2026-12-18).
2. Publishing (needs the user's approval and a LICENSE choice): `openenv push` to a Hugging Face Space (use `--exclude .gitignore`), PyPI, Hub push (`hub/` needs a git or PyPI pin for heptapod-gym in place of the path source).
3. Billing OOD set: built 2026-12-16, pushed (`2e95e73`) (spec: Task design, Billing OOD set). Split `ood` (seeds 30,000 to 30,499, 6,000 tasks, 5 billing families, lost-reply idempotency fault), Heptapod pinned at `721dbdf` (paid and void invoices owe 0). Left: baselines on `ood` (week 13).
4. Eval tooling: test-split runs, paired CIs / bootstrap, one command that reproduces the table.
5. Training assumptions: shaped reward for the ablation, fault-injection toggle, token-based caps once the policy tokenizer is fixed (likely Qwen).
6. Done 2026-12-16 (`a2c33bc`): negated mentions no longer count, the ticket-state lookup forbids other states; baselines re-scored, unchanged.
- Eval tooling done 2026-12-16 (`eca166c`, `20cdab3`): `eval/report.py` table with bootstrap CIs, pass^k, paired `--compare`; `eval/run.py --samples/--temperature` (refused for anthropic). Fault gap waits on the fault switch.
- Ablation switches done 2026-12-16 (`e7fec5c`, `aff7522`): fault levels off/default/up (`set_faults`, server reset option, `dataset(faults=)`, `run.py --faults`); shaped reward `Score.shaped` + `heptapod_shaped_reward`. Hub taskset has no faults option yet.
- API baselines done 2026-12-18 (final): test Ministral 38%, Haiku 98% (726 tasks), Sonnet 100% (74); ood Ministral 28% (pass^4 18%), Haiku 98%, DeepSeek V4 Flash 97%. Claude/DeepSeek rows partial (402s from parallel jobs). Table in the gym spec (Evaluation protocol). Lesson: on OpenRouter run jobs one at a time; test episodes cost ~1.5x validation (Haiku) and ~2x (Sonnet). Results in gitignored `results/`. `a1cedd7` max_tokens cap, `f7892f3` baselines workflow.
- Publishing 2026-12-18: MIT `8f36ba9`, README `f6e3bb3`. HF Docker Spaces need PRO (402), so no Space; image on GHCR via `image.yml` (`c95cf2e`; tags v* or manual). If a Space is ever wanted: push a `git archive` export plus root `__init__.py`/`client.py`/`server/__init__.py` stand-ins (openenv push wants the template layout) and PYTHONUTF8=1 on Windows. PyPI (Heptapod, then gym) and Environments Hub ON HOLD until training is done (user, 2026-12-18); see adapter-kit AGENTS.md item 2 for the name blockers.
7. Open decision (user's call): Heptapod schema examples ("e.g. C-1001") likely prime the invented-id failure mode.
8. Pre-existing lint: unused `import json` in `src/heptapod_gym/rollout.py`.
