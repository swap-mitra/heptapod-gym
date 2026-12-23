"""Rebuild the results table from eval JSONL files, with 95% bootstrap intervals.

    uv run python eval/report.py results/a-test.jsonl results/b-test.jsonl
    uv run python eval/report.py results/*-test.jsonl --compare results/a-test.jsonl results/b-test.jsonl

One row per file (one run). The metrics follow the spec's evaluation protocol. Per task, c of n
samples succeed: pass@1 is the mean of c/n, and pass^k the mean of C(c,k)/C(n,k), shown only when
every task has n >= k (`eval/run.py --samples 4`). Collateral and churn are the share of episodes
with any forbidden write or with a write later undone. Turns is the mean per episode, and invalid
is invalid calls per call. Intervals bootstrap over tasks (10,000 resamples, fixed seed, so a
rebuilt table matches). `--compare A B` is a paired bootstrap of pass@1(B) - pass@1(A) over the
tasks both runs share, and an interval that crosses zero is reported as no difference.

Records without a score (provider errors) are counted in the errors column, not scored. The timeouts
column counts episodes a local model failed by not replying in time; those are scored.
"""

import argparse
import json
import random
from collections import defaultdict
from math import comb
from pathlib import Path

RESAMPLES = 10_000


def load(path: Path) -> tuple[dict[str, list[dict]], int]:
    """Scored episodes by task id, and the number of unscored (error) records."""
    by_task: dict[str, list[dict]] = defaultdict(list)
    errors = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if not record.get("score"):
            errors += 1
            continue
        by_task[record["task_id"]].append(record)
    return dict(by_task), errors


def interval(values: list[float]) -> tuple[float, float, float]:
    """Mean of per-task values with a 95% percentile bootstrap interval over tasks."""
    rng = random.Random(0)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(RESAMPLES))
    return sum(values) / n, means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def pass_hat(episodes: list[dict], k: int) -> float:
    """τ-bench pass^k for one task: the chance k samples drawn from its n all succeed."""
    c = sum(e["success"] for e in episodes)
    return comb(c, k) / comb(len(episodes), k)


def share(episodes: list[dict], key) -> float:
    return sum(bool(key(e)) for e in episodes) / len(episodes)


def summary(by_task: dict[str, list[dict]]) -> dict[str, tuple[float, float, float] | float | None]:
    groups = list(by_task.values())
    n_min = min(len(g) for g in groups)
    episodes = [e for g in groups for e in g]
    return {
        "pass@1": interval([pass_hat(g, 1) for g in groups]),
        "pass^2": interval([pass_hat(g, 2) for g in groups]) if n_min >= 2 else None,
        "pass^4": interval([pass_hat(g, 4) for g in groups]) if n_min >= 4 else None,
        "collateral": interval([share(g, lambda e: e["score"].get("collateral")) for g in groups]),
        "churn": interval([share(g, lambda e: e["score"].get("churn")) for g in groups]),
        "turns": sum(e["turns"] for e in episodes) / len(episodes),
        "invalid": sum(e["n_invalid"] for e in episodes) / max(sum(e["turns"] for e in episodes), 1),
    }


def cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, tuple):
        mean, lo, hi = value
        return f"{mean:.0%} [{lo:.0%}, {hi:.0%}]"
    return f"{value:.2f}"


def compare(a: dict[str, list[dict]], b: dict[str, list[dict]]) -> tuple[int, tuple[float, float, float], str]:
    """Paired bootstrap of pass@1(b) - pass@1(a) over shared tasks, and the verdict."""
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise SystemExit("the two runs share no tasks")
    diff = interval([pass_hat(b[t], 1) - pass_hat(a[t], 1) for t in shared])
    mean, lo, hi = diff
    verdict = "no difference" if lo <= 0 <= hi else ("B is better" if mean > 0 else "A is better")
    return len(shared), diff, verdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path, help="eval JSONL files, one table row each")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"), help="paired bootstrap of B minus A")
    args = parser.parse_args()
    if not args.runs and not args.compare:
        parser.error("give run files, --compare A B, or both")

    loaded = {}
    for path in args.runs:
        by_task, errors = load(path)
        if not by_task:
            raise SystemExit(f"{path}: no scored episodes")
        loaded[path] = by_task, errors
    if loaded:
        metrics = ["pass@1", "pass^2", "pass^4", "collateral", "churn", "turns", "invalid"]
        print("| run | tasks | samples | errors | timeouts | " + " | ".join(metrics) + " |")
        print("|" + " --- |" * (5 + len(metrics)))
        for path, (by_task, errors) in loaded.items():
            s = summary(by_task)
            lo, hi = min(map(len, by_task.values())), max(map(len, by_task.values()))
            timeouts = sum(e.get("timed_out", False) for g in by_task.values() for e in g)
            print(f"| {path.stem} | {len(by_task)} | {lo if lo == hi else f'{lo}-{hi}'} | {errors} | {timeouts} | " + " | ".join(cell(s[m]) for m in metrics) + " |")

        families = sorted({e["family"] for by_task, _ in loaded.values() for g in by_task.values() for e in g})
        print("\n| family | " + " | ".join(p.stem for p in loaded) + " |")
        print("|" + " --- |" * (1 + len(loaded)))
        for family in families:
            row = []
            for by_task, _ in loaded.values():
                groups = [g for g in by_task.values() if g[0]["family"] == family]
                row.append(f"{sum(pass_hat(g, 1) for g in groups) / len(groups):.0%} ({len(groups)})" if groups else "-")
            print(f"| {family} | " + " | ".join(row) + " |")

    if args.compare:
        (a, _), (b, _) = (load(p) for p in args.compare)
        n, (mean, lo, hi), verdict = compare(a, b)
        names = [p.stem for p in args.compare]
        print(f"\npass@1 {names[1]} minus {names[0]} on {n} shared tasks: {mean:+.1%} [{lo:+.1%}, {hi:+.1%}], {verdict}")


if __name__ == "__main__":
    main()
