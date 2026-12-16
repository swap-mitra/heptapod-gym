import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("report", Path(__file__).parents[1] / "eval" / "report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def write(path, outcomes, errors=0):
    """outcomes: {task_id: [success, ...]}, one record per sample."""
    with path.open("w", encoding="utf-8") as f:
        for task_id, results in outcomes.items():
            for ok in results:
                score = {"success": ok, "collateral": [] if ok else ["x"], "churn": False}
                f.write(json.dumps({"task_id": task_id, "family": task_id.split("/")[0], "success": ok, "score": score, "turns": 2, "n_invalid": 1}) + "\n")
        for _ in range(errors):
            f.write(json.dumps({"task_id": "lookup/0/1", "family": "lookup", "error": "timeout"}) + "\n")
    return path


def test_metrics_follow_the_protocol(tmp_path):
    by_task, errors = report.load(write(tmp_path / "a.jsonl", {"lookup/0/1": [1, 1, 1, 0], "write/0/1": [1, 0, 0, 0]}, errors=2))
    s = report.summary(by_task)
    assert errors == 2
    assert s["pass@1"][0] == pytest.approx((3 / 4 + 1 / 4) / 2)
    assert s["pass^2"][0] == pytest.approx((3 / 6 + 0) / 2)  # C(3,2)/C(4,2) and C(1,2)/C(4,2)
    assert s["pass^4"][0] == 0
    assert s["collateral"][0] == pytest.approx(0.5)
    assert s["invalid"] == pytest.approx(0.5)
    mean, lo, hi = s["pass@1"]
    assert lo <= mean <= hi


def test_pass_hat_needs_enough_samples(tmp_path):
    by_task, _ = report.load(write(tmp_path / "a.jsonl", {"lookup/0/1": [1], "write/0/1": [0]}))
    s = report.summary(by_task)
    assert s["pass^2"] is None and s["pass^4"] is None


def test_paired_compare_calls_a_clear_gap_and_a_tie(tmp_path):
    ids = [f"lookup/0/{i}" for i in range(60)]
    weak, _ = report.load(write(tmp_path / "weak.jsonl", {t: [i % 3 == 0] for i, t in enumerate(ids)}))
    strong, _ = report.load(write(tmp_path / "strong.jsonl", {t: [True] for t in ids}))
    n, (mean, lo, hi), verdict = report.compare(weak, strong)
    assert n == 60 and mean > 0 and lo > 0 and verdict == "B is better"
    assert report.compare(weak, weak)[2] == "no difference"
