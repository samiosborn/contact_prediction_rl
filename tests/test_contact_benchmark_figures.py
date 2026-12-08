"""Regression checks for the historical contact benchmark export."""

import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_historical_quantitative_export(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("PIL")

    command = [
        sys.executable,
        "scripts/benchmarks/plot_contact_benchmarks.py",
        "quantitative",
        "--output",
        str(tmp_path),
    ]
    subprocess.run(command, cwd=ROOT, check=True)

    csv_export = tmp_path / "contact_benchmark_results.csv"
    with csv_export.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    assert len(rows) == 24
    assert [(row["condition"], row["success_percent"]) for row in rows[:2]] == [
        ("reaching", "100"),
        ("one-control lifting", "99.4"),
    ]
    assert rows[1]["episodes"] == "512"
    assert rows[1]["checkpoint"] == "model_650.pt"

    action = [row for row in rows if row["experiment"] == "action space"]
    assert Counter(row["condition"] for row in action) == {"one": 5, "three": 5}
    assert {(row["condition"], row["seed"]) for row in action if row["successful"] == "1"} == {
        ("one", "1"),
        ("one", "3"),
        ("one", "42"),
        ("three", "4"),
    }

    auxiliary = [row for row in rows if row["experiment"] == "auxiliary reconstruction"]
    assert Counter(row["condition"] for row in auxiliary) == {"prop": 3, "tactile": 3, "TR": 3, "FR": 3}
    assert {(row["episodes"], row["eval_seed"]) for row in auxiliary} == {("256", "42")}
    assert {(row["condition"], row["seed"], row["success_percent"], row["selected"]) for row in auxiliary if row["successful"] == "1" or row["selected"] == "1"} == {
        ("prop", "42", "99.6", "1"),
        ("tactile", "2", "84.0", "1"),
    }
    assert {row["source_revision"] for row in auxiliary} == {"02d719d00b33196d8819c2191f53fcf938b5b29c"}

    manifest = json.loads((tmp_path / "raw" / "plot_quantitative.json").read_text(encoding="utf-8"))
    assert len(manifest["inputs"]) == 3
    assert len(manifest["source_revision"]) == 40
    assert isinstance(manifest["git_status_porcelain"], list)

    exported = [
        csv_export,
        tmp_path / "action_space_seed_comparison.pdf",
        tmp_path / "auxiliary_reconstruction_comparison.pdf",
    ]
    assert all(path.read_bytes().startswith(b"%PDF") for path in exported[1:])
    first_export = [path.read_bytes() for path in exported]
    subprocess.run(command, cwd=ROOT, check=True)
    assert [path.read_bytes() for path in exported] == first_export
