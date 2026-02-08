from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPARE_SCRIPT = ROOT / "scripts" / "perf" / "compare_benchmark.py"
COLLECT_SCRIPT = ROOT / "scripts" / "perf" / "collect_benchmark.py"
BASELINE_JSON = ROOT / "benchmarks" / "baseline_normal20.json"
CONTRACT_JSON = ROOT / "configs" / "perf_contract.example.json"


def run_py(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def test_compare_baseline_vs_baseline_passes(tmp_path: Path) -> None:
    report = tmp_path / "report.json"
    proc = run_py(
        [
            str(COMPARE_SCRIPT),
            "--baseline",
            str(BASELINE_JSON),
            "--candidate",
            str(BASELINE_JSON),
            "--contract",
            str(CONTRACT_JSON),
            "--output",
            str(report),
        ]
    )

    assert proc.returncode == 0, proc.stderr + "\n" + proc.stdout
    assert report.exists()
    content = json.loads(report.read_text(encoding="utf-8"))
    assert content["passed"] is True


def test_compare_detects_regression(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate_regressed.json"
    report = tmp_path / "report.json"

    data = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    # Push one strict metric over tolerance to force a regression.
    data["centerline_summary"]["aggregates"]["pred2gt_mean"]["mean"] += 0.2
    candidate.write_text(json.dumps(data, indent=2), encoding="utf-8")

    proc = run_py(
        [
            str(COMPARE_SCRIPT),
            "--baseline",
            str(BASELINE_JSON),
            "--candidate",
            str(candidate),
            "--contract",
            str(CONTRACT_JSON),
            "--output",
            str(report),
        ]
    )

    assert proc.returncode != 0
    content = json.loads(report.read_text(encoding="utf-8"))
    assert content["passed"] is False


def test_collect_from_csv_builds_summary(tmp_path: Path) -> None:
    csv_path = tmp_path / "compare_summary.csv"
    out_json = tmp_path / "benchmark.json"

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["case", "pred2gt_mean", "gt2pred_mean", "coverage_pred@1mm", "coverage_gt@1mm"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "case": "Case_1",
                "pred2gt_mean": "0.50",
                "gt2pred_mean": "0.55",
                "coverage_pred@1mm": "0.95",
                "coverage_gt@1mm": "0.94",
            }
        )
        writer.writerow(
            {
                "case": "Case_2",
                "pred2gt_mean": "0.60",
                "gt2pred_mean": "0.62",
                "coverage_pred@1mm": "0.93",
                "coverage_gt@1mm": "0.92",
            }
        )

    proc = run_py(
        [
            str(COLLECT_SCRIPT),
            "--name",
            "test_benchmark",
            "--centerline-csv",
            str(csv_path),
            "--output",
            str(out_json),
        ]
    )

    assert proc.returncode == 0, proc.stderr + "\n" + proc.stdout
    content = json.loads(out_json.read_text(encoding="utf-8"))
    assert content["name"] == "test_benchmark"
    assert content["centerline_summary"]["case_count"] == 2
