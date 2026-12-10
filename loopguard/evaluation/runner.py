"""Reproducible P0 benchmark runner: Unprotected vs Rule-Based LoopGuard."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from loopguard.evaluation.metrics import compute_benchmark_metrics
from loopguard.monitoring.trajectory import TrajectoryRecorder
from loopguard.policy.rule_policy import RuleBasedPolicy
from loopguard.schemas import BenchmarkResult
from simulator.environment import SimulationEnvironment
from simulator.scenarios import generate_all_scenarios


def run_benchmark(
    cases_per_family: int = 5,
    start_seed: int = 0,
    output_dir: str | Path = "benchmarks/results",
) -> tuple[BenchmarkResult, BenchmarkResult]:
    """Run all eight scenario families on Unprotected and Rule-Based configurations."""
    scenarios = generate_all_scenarios(cases_per_family=cases_per_family, start_seed=start_seed)
    env = SimulationEnvironment()
    rule_policy = RuleBasedPolicy()

    unprotected_results = [env.run(s, policy=None) for s in scenarios]
    unprotected_metrics = compute_benchmark_metrics("unprotected_agent", unprotected_results)

    rule_results = [env.run(s, policy=rule_policy) for s in scenarios]
    rule_metrics = compute_benchmark_metrics(
        "rule_based_loopguard",
        rule_results,
        baseline_wasted_calls=unprotected_metrics.wasted_tool_calls,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    TrajectoryRecorder.save_trajectories_jsonl(
        [r.trajectory for r in unprotected_results],
        out_path / "unprotected_trajectories.jsonl",
    )
    TrajectoryRecorder.save_trajectories_jsonl(
        [r.trajectory for r in rule_results],
        out_path / "rule_based_trajectories.jsonl",
    )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cases_per_family": cases_per_family,
        "total_scenarios": len(scenarios),
        "unprotected": unprotected_metrics.model_dump(),
        "rule_based": rule_metrics.model_dump(),
    }
    (out_path / "p0_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return unprotected_metrics, rule_metrics


def print_report(unprotected: BenchmarkResult, rule_based: BenchmarkResult) -> None:
    """Print a clean human-readable comparison report."""
    print("\n=== LoopGuard P0 Benchmark Report ===")
    print(f"Total tasks per configuration: {unprotected.total_tasks}")
    print("-" * 68)
    print(f"{'Metric':<38} {'Unprotected':>12} {'Rule-Based':>12}")
    print("-" * 68)
    print(
        f"{'Completed tasks':<38} "
        f"{unprotected.completed_tasks:>12} {rule_based.completed_tasks:>12}"
    )
    print(
        f"{'Task Completion Rate (TCR %)':<38} "
        f"{unprotected.task_completion_rate:>11.2f}% {rule_based.task_completion_rate:>11.2f}%"
    )
    print(
        f"{'Total tool calls':<38} "
        f"{unprotected.total_tool_calls:>12} {rule_based.total_tool_calls:>12}"
    )
    print(
        f"{'Wasted tool calls':<38} "
        f"{unprotected.wasted_tool_calls:>12} {rule_based.wasted_tool_calls:>12}"
    )
    wcr_str = f"{rule_based.wasted_call_reduction:.2f}%" if rule_based.wasted_call_reduction is not None else "N/A"
    print(f"{'Wasted Call Reduction (WCR)':<38} {'-':>12} {wcr_str:>12}")
    print(
        f"{'Recovery Success Rate (RSR %)':<38} "
        f"{'-':>12} {rule_based.recovery_success_rate:>11.2f}%"
    )
    print(
        f"{'False Intervention Rate (FIR %)':<38} "
        f"{'-':>12} {rule_based.false_intervention_rate:>11.2f}%"
    )
    print("-" * 68)
    print("\nPer-Scenario Breakdown (Rule-Based):")
    for family, stats in rule_based.scenario_breakdown.items():
        print(
            f"  {family:<26} "
            f"TCR: {stats['completed']}/{stats['total']} ({stats['tcr']:>5.1f}%) | "
            f"Wasted: {stats['wasted_calls']:>3} | "
            f"Interv: {stats['interventions']:>2} | "
            f"FalseInt: {stats['false_interventions']:>2}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoopGuard P0 benchmark.")
    parser.add_argument("--cases-per-family", type=int, default=5)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="benchmarks/results")
    args = parser.parse_args()

    unprotected, rule_based = run_benchmark(
        cases_per_family=args.cases_per_family,
        start_seed=args.start_seed,
        output_dir=args.output_dir,
    )
    print_report(unprotected, rule_based)


if __name__ == "__main__":
    main()
