"""Reproducibility checks for evaluate.py (synthetic fixtures only)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _evaluate(out):
    subprocess.run([sys.executable, "evaluate.py", "--fixtures", "alternating", "--dwells", "1",
                    "--seeds", "42", "--out", str(out)], cwd=ROOT, check=True, capture_output=True)
    report = json.loads(out.read_text(encoding="utf-8"))
    report.pop("git_revision")
    return report


def test_evaluation_is_reproducible_and_labelled(tmp_path):
    models = sorted((p.name, p.stat().st_mtime_ns) for p in (ROOT / "models").iterdir())
    first, second = _evaluate(tmp_path / "a.json"), _evaluate(tmp_path / "b.json")
    assert first == second
    assert first["data"].startswith("SYNTHETIC")
    run = first["configurations"][0]["runs"][0]
    # Original PR #2 fixture (seed 42): 3 of 16 held-out windows within radius.
    assert (run["seed"], run["hits"], run["targets"]) == (42, 3, 16)
    assert run["raw_max_power_hit_rate"] == 1.0
    # Evaluation must not overwrite installed model artifacts.
    assert sorted((p.name, p.stat().st_mtime_ns) for p in (ROOT / "models").iterdir()) == models
