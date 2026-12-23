# Contributing to Heptapod Gym

Thanks for your interest in improving Heptapod Gym. This guide covers setup, the conventions the code follows, and how to propose a change.

By participating, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/swap-mitra/heptapod-gym.git
cd heptapod-gym
uv run --locked pytest
```

The suite needs no Docker, GPU, or API key: the mock backends start in-process. `hub/` is its own project; on Linux, run `uv run --locked pytest` from that folder too.

## Proposing a change

1. For anything beyond a small fix, open an issue first so the approach can be agreed before you write code.
2. Create a branch from `main`.
3. Make the change with tests. A bug fix starts with a test that reproduces the bug and fails without the fix.
4. Run `uv run --locked pytest` and make sure it passes.
5. Open a pull request and fill in the template. CI must pass before merging.

## Conventions

- **Follow the existing code.** Match the nearest existing pattern rather than introducing a new one.
- **Dependencies:** prefer the standard library and what `pyproject.toml` already has. A new dependency needs a stated reason in the pull request.
- **Task changes break comparisons.** Changing a template, the world generator, or the verifier can change scores, so say in the pull request which baselines it affects.
- **A new task template** needs a correct solution that scores 1.0 and wrong ones that score 0.
- **A way to score without doing the work** is a verifier bug. Add it to `tests/test_redteam.py` with the fix.
- **Never train on `validation`, `test`, or `ood` tasks.**
- **No real credentials or customer data**, anywhere. The mock credentials are throwaway fixtures.
- **Comments** explain why, not what.

## Commit messages

- Imperative subject line under about 72 characters, for example `Add a refund task family`.
- A body that explains why the change is needed.
- One logical change per commit.

## Reporting bugs and security issues

Report bugs through [GitHub issues](https://github.com/swap-mitra/heptapod-gym/issues/new/choose). Report security vulnerabilities privately, as described in [SECURITY.md](SECURITY.md).
