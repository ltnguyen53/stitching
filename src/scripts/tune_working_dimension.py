#!/usr/bin/env python3
"""Compare working dimensions for the CPU Homography-only pipeline."""

from __future__ import annotations
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def read_number(row: dict[str, str], column: str) -> float | None:
    try:
        value = float(row[column])
    except (KeyError, TypeError, ValueError):
        return None
    return value if value == value and abs(value) != float("inf") else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Prepared dataset directory.")
    parser.add_argument("--executable", type=Path, required=True, help="Compiled C++ executable.")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory for tuning outputs.")
    parser.add_argument("--candidates", type=int, nargs="+", default=[1280, 1600, 1920],
                        help="Working dimensions to compare; each must be in [256, 8192].")
    parser.add_argument("--include-resolution-aware", action="store_true",
                        help="Also test the per-level 1280/1920/3840 working-dimension policy.")
    parser.add_argument("--runs", type=int, default=3, help="Timed repetitions per case.")
    args = parser.parse_args()

    if not args.dataset.is_dir() or not args.executable.is_file():
        parser.error("--dataset must exist and --executable must point to a built program.")
    if args.runs < 1 or not args.candidates or any(not 256 <= value <= 8192 for value in args.candidates):
        parser.error("runs must be positive and every candidate must be in [256, 8192].")
    if len(set(args.candidates)) != len(args.candidates):
        parser.error("Candidate working dimensions must be unique.")

    args.results_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    policies: list[tuple[str, int | None]] = [("fixed", value) for value in args.candidates]
    if args.include_resolution_aware:
        policies.insert(0, ("resolution-aware", None))

    for policy, candidate in policies:
        label = "resolution_aware" if policy == "resolution-aware" else f"fixed_{candidate}"
        candidate_dir = args.results_dir / label
        command = [
            sys.executable, str(Path(__file__).with_name("benchmark_dataset.py")),
            "--dataset", str(args.dataset), "--executable", str(args.executable),
            "--results-dir", str(candidate_dir), "--runs", str(args.runs),
            "--scale-policy", policy,
        ]
        if policy == "fixed":
            command += ["--fixed-working-dimension", str(candidate)]
        completed = subprocess.run(command, text=True, check=False)
        summary_path = candidate_dir / "benchmark_summary.csv"
        if completed.returncode != 0 or not summary_path.is_file():
            records.append({
                "policy": policy, "working_dimension": candidate, "cases": 0,
                "execution_failures": 12, "quality_pass": 0, "quality_warning": 0,
                "quality_fail": 12, "mean_normalized_rmse": None,
                "mean_normalized_p90": None, "mean_runtime_ms": None, "feasible": False,
            })
            continue

        with summary_path.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        execution_failures = sum(row.get("Execution status") != "PASS" for row in rows)
        quality_pass = sum(row.get("Quality status") == "PASS" for row in rows)
        quality_warning = sum(row.get("Quality status") == "WARNING" for row in rows)
        quality_fail = sum(row.get("Quality status") == "FAIL" for row in rows)
        rmse = [read_number(row, "Normalized Homography hold-out RMSE") for row in rows]
        p90 = [read_number(row, "Normalized Homography hold-out P90") for row in rows]
        runtime = [read_number(row, "End-to-end average time (ms)") for row in rows]
        rmse = [value for value in rmse if value is not None]
        p90 = [value for value in p90 if value is not None]
        runtime = [value for value in runtime if value is not None]
        feasible = (len(rows) == 12 and execution_failures == 0 and quality_fail == 0
                    and len(rmse) == len(p90) == len(runtime) == 12)
        records.append({
            "policy": policy, "working_dimension": candidate, "cases": len(rows),
            "execution_failures": execution_failures, "quality_pass": quality_pass,
            "quality_warning": quality_warning, "quality_fail": quality_fail,
            "mean_normalized_rmse": sum(rmse) / len(rmse) if rmse else None,
            "mean_normalized_p90": sum(p90) / len(p90) if p90 else None,
            "mean_runtime_ms": sum(runtime) / len(runtime) if runtime else None,
            "feasible": feasible,
        })

    report = args.results_dir / "tuning_summary.csv"
    with report.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    feasible_records = [record for record in records if record["feasible"]]
    if feasible_records:
        best = min(feasible_records, key=lambda row: (
            -int(row["quality_pass"]), float(row["mean_normalized_rmse"]),
            float(row["mean_normalized_p90"]), float(row["mean_runtime_ms"])))
        result = {
            "pipeline": "CPU_HOMOGRAPHY_ONLY",
            "selection_status": "FEASIBLE_CANDIDATE_FOUND",
            "selected_policy": best["policy"],
            "best_working_dimension": best["working_dimension"],
            "ranking": "more PASS cases, then lower normalized Homography RMSE, lower normalized P90, then lower runtime",
            "quality_gate": "12/12 cases executed; zero FAIL cases; all metrics available",
            "scope_limit": "Runtime working-dimension tuning only; algorithm constants remain compile-time.",
            "summary_csv": str(report),
        }
    else:
        result = {
            "pipeline": "CPU_HOMOGRAPHY_ONLY", "selection_status": "NO_FEASIBLE_CANDIDATE",
            "selected_policy": None, "best_working_dimension": None,
            "quality_gate": "12/12 cases executed; zero FAIL cases; all metrics available",
            "scope_limit": "No candidate passed the predefined quality gate.",
            "summary_csv": str(report),
        }

    (args.results_dir / "best_runtime_config.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if feasible_records else 2


if __name__ == "__main__":
    raise SystemExit(main())
